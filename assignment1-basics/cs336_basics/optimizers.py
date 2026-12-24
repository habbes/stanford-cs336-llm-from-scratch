from collections.abc import Callable, Iterable
from typing import Optional
import torch
import math

def cosine_annealing_learning_rate_schedule(t: int, lr_max: float, lr_min: float, warmup_iters: int, cos_iters: int) -> float:
    """
    Implements the cosine annealing learing rate scheduler.

    Args:
        t: current optimizer iteration
        lr_max: maximum learning rate
        lr_min: minimum (final) learning rate
        warmup_iters: the number of warm-up iterations
        cos_iters: the final iteration of cosine annealing
    
    Returns:
        lr: the learning rate to use for this iteration
    """
    if t < warmup_iters:
        return (t/warmup_iters) * lr_max

    if t <= cos_iters:
        return lr_min + 1/2 * (1 + math.cos(math.pi * (t - warmup_iters)/(cos_iters - warmup_iters))) * (lr_max - lr_min)

    return lr_min

def clip_gradients_in_place(parameters: Iterable[torch.nn.Parameter], max_norm: float, eps: float=10e-6):
    """
    Performs gradient clipping in-place: if the L2 norm of the gradients of all the parametrs
    is less than max_norm, leave the gradients as is. Otherwise scale the gradients
    down by max_norm/(l2-norm + eps)

    Args:
        parameters (torch.Tensor): collection of model parameters
        max_norm (float): maximum l2 norm to enforce
        eps (float): small value added to denominator for numerical stability
    
    """
    l2_norm = math.sqrt(
        sum(
            torch.sum(p.grad * p.grad) for p in parameters if p.grad is not None
        ))

    if l2_norm >= max_norm:
        scaling_factor = max_norm / (l2_norm + eps)
        for p in parameters:
            if p.grad is not None:
                p.grad = p.grad * scaling_factor

class SGD(torch.optim.Optimizer):
    """
    A modified version of SGD (stochastic gradient descent)
    where the learning rate decays over time.
    The parameter update uses the following formula:
    p_next = p - (lr/sqrt(t + 1)) * gradient(loss(parameters, batch))

    where p is the value of a parameter at time t and p_next
    the value of the same parameter at time t + 1.
    """
    def __init__(self, params, lr=1e-3):
        if lr < 0:
            raise ValueError(f"Invalid learning rate {lr}.")
        
        # We must pass the parameters and default hyperparameters
        # to the base constructor.
        # The parameters might come in groups, but if we pass
        # a single collection of parameter objects, then the
        # base constructor will create a single group and assign
        # it the default hyperparams.
        defaults = { "lr": lr }
        super().__init__(params, defaults)
    
    def step(self, closure: Optional[Callable] = None):
        # The step() method should update the model's parameters.
        # During a training loop, this is called after the backward() pass
        # and therefore has access to the gradients on the last batch.

        # The API specifies that the called might pass a closure
        # to recompute the loss. We add support for that to comply with the API
        # but we won't need it in our example.
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"] # Get the learning rate
            for p in group["params"]:
                if p.grad is None:
                    continue
                
                # We can use the parameter's state to store arbitrary data
                # related to the parameter during backprop, the state persists
                # across calls to the step() function.
                state = self.state[p] # Get the state associated with parameter p.
                t = state.get("t", 0) # Get the iteration number from the state, or 0 if it's not yet set.
                grad = p.grad.data # Get the gradient of the loss with respect to p.
                p.data -= lr / math.sqrt(t + 1) * grad  # Update weight tensor in-place
                state["t"] = t + 1 # Increment iteration number
        
        return loss

class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr, betas, eps, weight_decay):
        if lr < 0:
            raise ValueError(f"Invalid learning rate {lr}.")

        beta1, beta2 = betas
        defaults = {
            "lr": lr,
            "beta1": beta1,
            "beta2": beta2,
            "eps": eps,
            "weight_decay": weight_decay,
            "step_count": 1
        }
        super().__init__(params, defaults)
    
    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1 = group["beta1"]
            beta2 = group["beta2"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]
            t = group["step_count"]
            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p]

                # initialized as 0 scalar for simplicity, but will be broadcasted
                # into tensor of shape p.data.shape by torch
                m = state.get("m", 0) 
                v = state.get("v", 0)

                grad = p.grad.data
                
                p.data -= lr * weight_decay * p.data # apply weight decay

                m = beta1 * m + (1 - beta1) * grad # update first moment estimate
                v = beta2 * v + (1 - beta2) * grad ** 2 # update second moment estimate
                # m and v are now tensors of shape p.data

                lr_t = lr * math.sqrt(1 - beta2**t) / (1 - beta1**t) # compute adjusted lr for iteration t
                p.data -= lr_t * m / (torch.sqrt(v) + eps)
                state["m"] = m
                state["v"] = v

            group["step_count"] = t + 1

        return loss
