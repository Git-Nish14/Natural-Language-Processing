"""Native PyTorch fine-tuning with optional mixed precision."""

import math
import random

from .data import write_json
from .metrics import binary_metrics


def device_for(requested="auto"):
    import torch
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Select a GPU runtime or explicitly choose CPU.")
    return torch.device("cuda" if requested == "auto" and torch.cuda.is_available()
                        else "cpu" if requested == "auto" else requested)


def score(model, tokenizer, texts, max_length, batch_size, device):
    import torch
    probabilities = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            encoded = tokenizer(texts[start:start + batch_size], truncation=True, max_length=max_length,
                                padding=True, return_tensors="pt")
            encoded = {key: value.to(device) for key, value in encoded.items()}
            probabilities.extend(model(**encoded).logits.softmax(dim=-1)[:, 1].cpu().tolist())
    return probabilities


def token_profile(tokenizer, rows, max_length):
    lengths = []
    for start in range(0, len(rows), 128):
        batch = tokenizer([row["text"] for row in rows[start:start + 128]], truncation=False)
        lengths.extend(len(ids) for ids in batch["input_ids"])
    return {"examples": len(rows), "max_tokens": max(lengths), "max_length": max_length,
            "truncated_examples": sum(length > max_length for length in lengths),
            "truncation_rate": sum(length > max_length for length in lengths) / len(lengths)}


def fit(name, training, validation, config, artifact, run):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
    from transformers import DataCollatorWithPadding, get_linear_schedule_with_warmup

    if config.get("selection_metric", "validation_f1") != "validation_f1":
        raise ValueError("This training loop selects checkpoints using validation F1.")
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = device_for(config.get("device", "auto"))
    model_id = config["models"][name]
    model_config = AutoConfig.from_pretrained(model_id, revision=config.get("revision", "main"),
                                            trust_remote_code=False)
    revision = getattr(model_config, "_commit_hash", None)
    if not revision:
        raise ValueError("Could not resolve a fixed model revision.")
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=False,
                                              use_fast=name != "deberta")
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id, revision=revision, num_labels=2,
        id2label={0: "BENIGN", 1: "INJECTION"}, label2id={"BENIGN": 0, "INJECTION": 1},
        trust_remote_code=False).to(device)
    checkpointing = config.get("gradient_checkpointing", False)
    if checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    max_length = config["max_length"]
    profiles = {"train": token_profile(tokenizer, training, max_length),
                "validation": token_profile(tokenizer, validation, max_length)}
    write_json(run / "token_lengths.json", profiles)
    examples = []
    for row in training:
        item = tokenizer(row["text"], truncation=True, max_length=max_length)
        item["labels"] = row["label"]
        examples.append(item)
    loader = DataLoader(examples, batch_size=config["train_batch_size"], shuffle=True,
                        collate_fn=DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8), num_workers=0,
                        generator=torch.Generator().manual_seed(seed))
    accumulation = config.get("gradient_accumulation_steps", 1)
    epochs = config["epochs"]
    if accumulation < 1 or epochs < 1:
        raise ValueError("Epochs and gradient accumulation must be positive integers.")
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                 weight_decay=config["weight_decay"])
    steps = math.ceil(len(loader) / accumulation) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(steps * config.get("warmup_ratio", 0.1)), steps)
    use_fp16 = device.type == "cuda" and config.get("fp16", True)
    use_bf16 = config.get("bf16", False)
    if use_bf16 and (use_fp16 or device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("BF16 requires a supported CUDA GPU and fp16=false.")
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    best_f1, best_epoch = -1, None
    history = []
    artifact.mkdir(parents=True, exist_ok=True)
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        for index, batch in enumerate(loader):
            batch = {key: value.to(device) for key, value in batch.items()}
            # The last accumulation window may contain fewer batches.
            start = (index // accumulation) * accumulation
            window_size = min(accumulation, len(loader) - start)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_fp16 or use_bf16):
                loss = model(**batch).loss
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"Nonfinite training loss at epoch {epoch + 1}, batch {index + 1}.")
            total_loss += float(loss.detach().cpu())
            scaler.scale(loss / window_size).backward()
            if (index + 1) % accumulation == 0 or index + 1 == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.get("max_grad_norm", 1.0))
                before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= before:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if (index + 1) % config.get("log_every_steps", 100) == 0:
                print(f"Epoch {epoch + 1}/{epochs}, batch {index + 1}/{len(loader)}: "
                      f"mean loss={total_loss / (index + 1):.4f}", flush=True)
        scores = score(model, tokenizer, [row["text"] for row in validation], max_length,
                       config["eval_batch_size"], device)
        values = binary_metrics([row["label"] for row in validation],
                                [int(value >= 0.5) for value in scores])
        history.append({"epoch": epoch + 1, "mean_batch_loss": total_loss / len(loader),
                        "validation": values})
        write_json(run / "training_history.json", history)
        if values["f1"] > best_f1:
            best_f1, best_epoch = values["f1"], epoch + 1
            model.save_pretrained(artifact, safe_serialization=True)
            tokenizer.save_pretrained(artifact)
        print(f"Epoch {epoch + 1}/{epochs}: validation F1={values['f1']:.4f}", flush=True)
    # Release the last epoch's model and optimizer before loading the selected checkpoint.
    del model, optimizer, scheduler, scaler, loader, loss, batch
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model = AutoModelForSequenceClassification.from_pretrained(
        artifact, local_files_only=True, trust_remote_code=False).to(device)
    details = {"pretrained_model": model_id, "pretrained_revision": revision, "device": str(device),
               "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
               "fp16": use_fp16, "bf16": use_bf16, "gradient_checkpointing": checkpointing,
               "selected_epoch": best_epoch,
               "checkpoint_selection": "maximum validation F1 at threshold 0.5; earliest tie wins",
               "determinism": "seeded; CUDA kernels may still introduce numerical variation"}
    return model, tokenizer, device, details
