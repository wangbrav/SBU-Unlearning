import torch
import torch.nn.functional as F
import inspect
from typing import Dict, Union, Any, Optional
from transformers import Trainer
import logging

logger = logging.getLogger(__name__)


class KLToRandomTrainer(Trainer):


    def __init__(
        self,
        *args,
        ref_model: Optional[torch.nn.Module] = None,
        kl_weight: float = 1.0,
        ce_weight: float = 1.0,
        temperature: float = 1.0,
        use_entropy_fallback: bool = False,
        **kwargs
    ):

        super().__init__(*args, **kwargs)


        self.ref_model = ref_model
        self.kl_weight = float(kl_weight)
        self.ce_weight = float(ce_weight)
        self.tau = float(temperature)
        self.use_entropy_fallback = bool(use_entropy_fallback)


        if self.kl_weight < 0 or self.ce_weight < 0:
            raise ValueError(f"Loss weights must be nonnegative: kl_weight={self.kl_weight}, ce_weight={self.ce_weight}")

        if self.tau <= 0:
            raise ValueError(f"Temperature must be positive: temperature={self.tau}")


        if self.ref_model is not None:
            logger.info("Freezing the reference model and switching to evaluation mode")
            self.ref_model.eval()
            for param in self.ref_model.parameters():
                param.requires_grad = False


        if self.ref_model is None and not self.use_entropy_fallback:
            logger.warning(
                "No reference model supplied. Enabling entropy maximization."
            )
            self.use_entropy_fallback = True


        logger.info(f"KLToRandomTrainer settings:")
        logger.info(f"  - KL weight: {self.kl_weight}")
        logger.info(f"  - CE weight: {self.ce_weight}")
        logger.info(f"  - Temperature: {self.tau}")
        logger.info(f"  - Entropy maximization: {self.use_entropy_fallback}")
        logger.info(f"  - Reference model: {'loaded' if self.ref_model is not None else 'not loaded'}")

    def _set_signature_columns_if_needed(self):


        if self._signature_columns is None:

            signature = inspect.signature(self.model.forward)
            self._signature_columns = list(signature.parameters.keys())

            self._signature_columns += list(set(["label", "label_ids"] + self.label_names))

            self._signature_columns.append('factor')

    def _prepare_ref_model_inputs(
        self,
        inputs: Dict[str, Any],
        ref_device: torch.device
    ) -> Dict[str, Any]:


        ref_inputs = {}
        for key, value in inputs.items():

            if key == "labels":
                continue


            if isinstance(value, torch.Tensor):
                ref_inputs[key] = value.to(ref_device)
            else:
                ref_inputs[key] = value

        return ref_inputs

    def _compute_ce_loss(
        self,
        shift_logits: torch.Tensor,
        shift_labels: torch.Tensor,
        valid_mask: torch.Tensor,
        valid_counts: torch.Tensor,
        sample_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:


        ce_loss_fct = torch.nn.CrossEntropyLoss(reduction="none")


        ce_token = ce_loss_fct(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1)
        ).view(shift_logits.size(0), -1)  # [B, T-1]


        ce_per_sample = ce_token.sum(dim=-1) / valid_counts  # [B]


        if sample_mask is not None:
            ce_per_sample = ce_per_sample[sample_mask]


        if ce_per_sample.numel() > 0:
            return ce_per_sample.mean()
        else:
            return torch.tensor(0.0, device=shift_logits.device, dtype=shift_logits.dtype)

    def _compute_kl_loss(
        self,
        shift_logits: torch.Tensor,
        ref_shift_logits: torch.Tensor,
        valid_mask: torch.Tensor,
        valid_counts: torch.Tensor,
        sample_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:


        student_log_probs = F.log_softmax(shift_logits / self.tau, dim=-1)  # [B, T-1, V]
        teacher_probs = F.softmax(ref_shift_logits / self.tau, dim=-1)      # [B, T-1, V]


        kl_per_token = F.kl_div(
            student_log_probs,
            teacher_probs,
            reduction='none'
        ).sum(dim=-1)  # [B, T-1]


        if sample_mask is not None:
            kl_per_token = kl_per_token[sample_mask]
            valid_mask = valid_mask[sample_mask]
            valid_counts = valid_counts[sample_mask]


        if kl_per_token.numel() > 0:
            kl_per_sample = (kl_per_token * valid_mask).sum(dim=-1) / valid_counts  # [B_subset]

            return kl_per_sample.mean() * (self.tau ** 2)
        else:
            return torch.tensor(0.0, device=shift_logits.device, dtype=shift_logits.dtype)

    def _compute_entropy_loss(
        self,
        shift_logits: torch.Tensor,
        valid_mask: torch.Tensor,
        valid_counts: torch.Tensor,
        sample_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:


        probs = F.softmax(shift_logits / self.tau, dim=-1)          # [B, T-1, V]
        log_probs = F.log_softmax(shift_logits / self.tau, dim=-1)  # [B, T-1, V]


        neg_entropy_per_token = (probs * log_probs).sum(dim=-1)  # [B, T-1]


        if sample_mask is not None:
            neg_entropy_per_token = neg_entropy_per_token[sample_mask]
            valid_mask = valid_mask[sample_mask]
            valid_counts = valid_counts[sample_mask]


        if neg_entropy_per_token.numel() > 0:
            neg_entropy_per_sample = (neg_entropy_per_token * valid_mask).sum(dim=-1) / valid_counts

            return neg_entropy_per_sample.mean() * (self.tau ** 2)
        else:
            return torch.tensor(0.0, device=shift_logits.device, dtype=shift_logits.dtype)

    def compute_loss(
        self,
        model: torch.nn.Module,
        inputs: Dict[str, Union[torch.Tensor, Any]],
        return_outputs: bool = False,
        num_items_in_batch: int = None,
    ) -> Union[torch.Tensor, tuple]:


        factors = inputs.pop("factor", None)  # [B]
        if factors is None:
            logger.warning("Missing 'factor' key. Treating all samples as retain examples.")

        labels = inputs["labels"]  # [B, T]


        outputs = model(**inputs)
        logits = outputs.logits.float()


        shift_logits = logits[..., :-1, :].contiguous()       # [B, T-1, V]
        shift_labels = labels[..., 1:].contiguous()           # [B, T-1]


        valid_mask = (shift_labels != -100)                   # [B, T-1]
        valid_counts = valid_mask.sum(dim=-1).clamp_min(1).float()


        total_loss = 0.0


        retain_mask = None
        if factors is not None:
            retain_mask = (factors > 0)  # [B]


        if retain_mask is None or retain_mask.any():
            ce_loss = self._compute_ce_loss(
                shift_logits,
                shift_labels,
                valid_mask,
                valid_counts,
                sample_mask=retain_mask
            )
            total_loss = total_loss + self.ce_weight * ce_loss


        forget_mask = None
        if factors is not None:
            forget_mask = (factors < 0)  # [B]


        has_forget_samples = (forget_mask is None) or forget_mask.any()

        if has_forget_samples:
            if self.use_entropy_fallback or self.ref_model is None:

                entropy_loss = self._compute_entropy_loss(
                    shift_logits,
                    valid_mask,
                    valid_counts,
                    sample_mask=forget_mask
                )
                total_loss = total_loss + self.kl_weight * entropy_loss

            else:

                ref_device = next(self.ref_model.parameters()).device

                with torch.no_grad():

                    ref_inputs = self._prepare_ref_model_inputs(inputs, ref_device)


                    ref_outputs = self.ref_model(**ref_inputs)
                    ref_logits = ref_outputs.logits.float()
                    ref_shift_logits = ref_logits[..., :-1, :].contiguous()


                    ref_shift_logits = ref_shift_logits.to(shift_logits.device)


                kl_loss = self._compute_kl_loss(
                    shift_logits,
                    ref_shift_logits,
                    valid_mask,
                    valid_counts,
                    sample_mask=forget_mask
                )
                total_loss = total_loss + self.kl_weight * kl_loss


        return (total_loss, outputs) if return_outputs else total_loss
