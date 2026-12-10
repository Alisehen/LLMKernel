import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Model that performs a sequence of operations:
        - Matrix multiplication
        - Summation
        - Max
        - Average pooling
        - LogSumExp
        - LogSumExp
    """
    def __init__(self, in_features, out_features):
        super(Model, self).__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_features).
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, 1).
        """
        x = torch.relu(self.linear(x))
        x = x.unflatten(1, (-1, 16)).sum(dim=-1)
        x = x.unflatten(1, (-1, 4)).amax(dim=-1)
        x = x.unflatten(1, (-1, 4)).mean(dim=-1)
        x = x.unflatten(1, (-1, 4)).logsumexp(dim=-1)
        x = x.logsumexp(dim=1, keepdim=True)
        return x

batch_size = 1024
in_features  = 8192  
out_features = 8192

def get_inputs():
    return [torch.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features]