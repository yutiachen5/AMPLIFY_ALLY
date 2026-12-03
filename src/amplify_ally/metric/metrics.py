import math
import json
import copy
from torch import Tensor
from accelerate import Accelerator
from collections import defaultdict


class Metrics(defaultdict):
    """A dict-like class for logging, persisting metrics during training."""

    def __init__(self):
        super().__init__(int)

        # Only these eval sets get a best-model checkpoint (min val ppl, or max SCC for pg)
        self.best_val_ppl = {"uniref20": float("inf"), "pg": float("-inf")}
        self.best_mdl_state = {"uniref20": None, "pg": None}

    def state_dict(self):
        # Best scores/weights ride along in each checkpoint so a resume keeps the best-so-far as of that
        # checkpoint (not a later one). Kept out of the dict items, which must all be numeric for log().
        return {
            **dict(self),
            "_best_val_ppl": dict(self.best_val_ppl),
            "_best_mdl_state": dict(self.best_mdl_state),
        }

    def load_state_dict(self, state_dict):
        state_dict = dict(state_dict)
        best_val_ppl = state_dict.pop("_best_val_ppl", {})
        best_mdl_state = state_dict.pop("_best_mdl_state", {})
        for k, v in state_dict.items():
            self[k] = v
        # Older checkpoints have no best state; sets not tracked anymore are ignored
        for eval_set in self.best_val_ppl:
            if best_mdl_state.get(eval_set) is not None:
                self.best_val_ppl[eval_set] = best_val_ppl[eval_set]
                self.best_mdl_state[eval_set] = best_mdl_state[eval_set]

    def _is_better(self, eval_set, current_val):
        if eval_set == "pg":
            return current_val > self.best_val_ppl[eval_set]
        return current_val < self.best_val_ppl[eval_set]

    def _save_best(self, eval_set, current_val, accelerator, model):
        self.best_val_ppl[eval_set] = current_val
        unwrapped = accelerator.unwrap_model(model)
        self.best_mdl_state[eval_set] = copy.deepcopy(
            {k: v.cpu() for k, v in unwrapped.state_dict().items()}
        )

    def log(self, accelerator: Accelerator, json_path: str, model=None):
        pg_scores = {k: self.pop(k) for k in list(self.keys()) if k.startswith("proteingym_scc_")} # main process only, not distributed tensors

        # Aggregate ALL metrics across devices (only required for local counters!)
        metrics_agg = Tensor(list(self.values())).to(accelerator.device, non_blocking=True)
        metrics_agg = accelerator.reduce(metrics_agg, reduction="sum").detach().cpu().numpy()
        metrics_agg = {k: v for k, v in zip(self.keys(), metrics_agg)}

        # Update global values
        self["num_samples"] = self["num_samples"] + metrics_agg["local_num_samples"]
        self["num_tokens"] = self["num_tokens"] + metrics_agg["local_num_tokens"]
        self["num_masked_tokens"] = self["num_masked_tokens"] + metrics_agg["local_num_train_pred"]

        # Build the metrics to log
        metrics_log = dict()
        metrics_log["num_epochs"] = self["num_epochs"]
        metrics_log["num_steps"] = self["num_steps"]
        metrics_log["grad_norm_before_clip"] = self["grad_norm"]
        metrics_log["weight_norm"] = self["weight_norm"]
        metrics_log["learning_rate"] = self["learning_rate"]
        metrics_log["lambdanet_learning_rate"] = self["lambdanet_learning_rate"]
        metrics_log["num_samples"] = self["num_samples"]
        metrics_log["num_tokens"] = self["num_tokens"]
        metrics_log["num_masked_tokens"] = self["num_masked_tokens"]
        metrics_log["lambda_mean"] = self["lambda_mean"]
        metrics_log["constraint_violations"] = self["constraint_violations"]
        
        if metrics_agg["local_num_train_pred"] > 0:
            metrics_log["train_loss"] = metrics_agg["local_sum_train_loss"] / metrics_agg["local_num_train_pred"]
            metrics_log["train_perplexity"] = math.exp(
                metrics_agg["local_sum_train_loss"] / metrics_agg["local_num_train_pred"]
            )
            metrics_log["train_accuracy"] = metrics_agg["local_num_train_correct"] / metrics_agg["local_num_train_pred"]

        for eval_set in set(k.split("_")[1] for k in self.keys() if "_val_" in k):
            metrics_log[f"{eval_set}_val_loss"] = (
                metrics_agg[f"local_{eval_set}_sum_val_loss"] / metrics_agg[f"local_{eval_set}_num_val_pred"]
            )
            metrics_log[f"{eval_set}_val_perplexity"] = math.exp(
                metrics_agg[f"local_{eval_set}_sum_val_loss"] / metrics_agg[f"local_{eval_set}_num_val_pred"]
            )
            metrics_log[f"{eval_set}_val_accuracy"] = (
                metrics_agg[f"local_{eval_set}_num_val_correct"] / metrics_agg[f"local_{eval_set}_num_val_pred"]
            )

            if eval_set in self.best_val_ppl and self._is_better(eval_set, metrics_log[f"{eval_set}_val_perplexity"]):
                self._save_best(eval_set, metrics_log[f"{eval_set}_val_perplexity"], accelerator, model)

        if pg_scores:
            for k, v in pg_scores.items():
                metrics_log[k] = v
            pg_scc_all = pg_scores.get("proteingym_scc_all", next(iter(pg_scores.values())))
            if self._is_better("pg", pg_scc_all):
                self._save_best("pg", pg_scc_all, accelerator, model)

        # Log the metrics
        accelerator.log(metrics_log)

        # Reset the local counters
        for k in metrics_agg.keys():
            if "local" in k:
                self.pop(k)

        # Log the metrics in a JSON
        if accelerator.is_main_process:
            metrics_log = {k: str(v) for k, v in metrics_log.items()}
            with open(json_path, "ab+") as f:
                f.seek(0, 2)  # Go to the end of file
                if f.tell() == 0:  # Check if file is empty
                    f.write(json.dumps([metrics_log]).encode())  # If empty, write an array
                else:
                    f.seek(-1, 2)
                    f.truncate()  # Remove the last character, open the array
                    f.write(" , ".encode())  # Write the separator
                    f.write(json.dumps(metrics_log).encode())  # Dump the dictionary
                    f.write("]".encode())  # Close the array
