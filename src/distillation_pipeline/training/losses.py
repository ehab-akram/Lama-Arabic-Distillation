import torch
import torch.nn as nn
import torch.nn.functional as F


class DistillationLoss(nn.Module):
    def __init__(self, ModelConfig):
        """
        Args:
            temperature (float): Temperature for softening logits.
            alpha (float): Weight for the KL divergence loss.
                           The CE loss weight will be (1 - alpha).
        """
        super(DistillationLoss, self).__init__()
        self.temperature = ModelConfig["TEMPERATURE"]
        self.alpha = ModelConfig["ALPHA"]
        self.kl_div_loss = nn.KLDivLoss(reduction=ModelConfig["REDUCTION"])
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=ModelConfig["IGNORE_INDEX"])  # Ignore padding tokens in labels

    def forward(self, student_logits, teacher_logits, labels):
        """
        Args:
            student_logits (torch.Tensor): Student model logits (batch_size, seq_len, vocab_size).
            teacher_logits (torch.Tensor): Teacher model logits (batch_size, seq_len, vocab_size).
            labels (torch.Tensor): Ground truth token ids (batch_size, seq_len).

        Returns:
            torch.Tensor: Combined loss value.
        """
        
        # DEBUG: Check for NaN or inf values and handle them
        if torch.isnan(student_logits).any() or torch.isinf(student_logits).any():
            print("WARNING: Student logits contain NaN or inf values!")
            # Replace with small random values instead of zeros
            student_logits = torch.where(
                torch.isnan(student_logits) | torch.isinf(student_logits),
                torch.rand_like(student_logits) * 0.01,
                student_logits
            )
            
        if torch.isnan(teacher_logits).any() or torch.isinf(teacher_logits).any():
            print("WARNING: Teacher logits contain NaN or inf values!")
            teacher_logits = torch.where(
                torch.isnan(teacher_logits) | torch.isinf(teacher_logits),
                torch.rand_like(teacher_logits) * 0.01,
                teacher_logits
            )

        # Flatten tensors for CE loss: (batch_size * seq_len, vocab_size) and (batch_size * seq_len)
        student_logits_flat = student_logits.view(-1, student_logits.size(-1))
        labels_flat = labels.view(-1)

        # DEBUG: Check if all labels are masked
        valid_labels = (labels_flat != -100)
        if valid_labels.sum() == 0:
            print("ERROR: All labels are masked! This will cause loss=0")
            # Return a small non-zero loss to prevent training from stopping
            return torch.tensor(0.1, requires_grad=True, device=student_logits.device)

        # Cross-Entropy Loss on student logits and ground truth
        ce_loss = self.ce_loss(student_logits_flat, labels_flat)
        
        # DEBUG: Check CE loss and clamp if too high
        if torch.isnan(ce_loss) or torch.isinf(ce_loss):
            print(f"WARNING: CE loss is {ce_loss}, replacing with 0.1")
            ce_loss = torch.tensor(0.1, requires_grad=True, device=student_logits.device)
        else:
            # Clamp CE loss to prevent explosion
            ce_loss = torch.clamp(ce_loss, max=100.0)

        # Softmax with temperature on logits for KL Divergence
        # Add numerical stability to softmax
        student_logits_stable = student_logits - student_logits.max(dim=-1, keepdim=True)[0]
        teacher_logits_stable = teacher_logits - teacher_logits.max(dim=-1, keepdim=True)[0]
        
        student_log_probs = F.log_softmax(student_logits_stable / self.temperature, dim=-1)
        teacher_probs = F.softmax(teacher_logits_stable / self.temperature, dim=-1)

        # KL Divergence Loss between softened distributions
        kl_loss = self.kl_div_loss(student_log_probs, teacher_probs) * (self.temperature ** 2)
        
        # DEBUG: Check KL loss and clamp if too high
        if torch.isnan(kl_loss) or torch.isinf(kl_loss):
            print(f"WARNING: KL loss is {kl_loss}, replacing with 0.1")
            kl_loss = torch.tensor(0.1, requires_grad=True, device=student_logits.device)
        else:
            # Clamp KL loss to prevent explosion
            kl_loss = torch.clamp(kl_loss, max=100.0)

        # Combined loss
        total_loss = self.alpha * kl_loss + (1.0 - self.alpha) * ce_loss
        
        # Final safety check
        if torch.isnan(total_loss) or torch.isinf(total_loss):
            print(f"WARNING: Total loss is {total_loss}, using fallback")
            total_loss = torch.tensor(0.1, requires_grad=True, device=student_logits.device)
        
        # DEBUG: Log loss components occasionally
        if torch.rand(1).item() < 0.01:  # 1% chance to log
            print(f"Loss components - CE: {ce_loss:.4f}, KL: {kl_loss:.4f}, Total: {total_loss:.4f}")

        return total_loss
