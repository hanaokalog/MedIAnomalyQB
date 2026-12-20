
import torch.nn
import torch.distributions

BOTTLENECK_TYPES = ("qb", "unbounded", "hash", "ste", "fsq")


class QuasiBinarizingLayer(torch.nn.Module):
    """QB layer and, for the revision (v34), drop-in alternative bottlenecks at the same positions.

    bottleneck_type
      "qb"        sigmoid(h) + Laplace(1/eps)        (the method; bounded input, so eps-LDP per element)
      "unbounded" h + Laplace(1/eps)                 (noisy latent without bounding: the encoder can outscale the noise)
      "hash"      sigmoid(h + Laplace(1/eps))        (semantic-hashing order: noise before the squashing; sigmoid is
                                                      invertible, so the information is not bounded either)
      "ste"       1[sigmoid(h) > 1/2], straight-through gradient   (deterministic binary code, exactly <= 1 bit)
      "fsq"       round(sigmoid(h) (L-1)) / (L-1), straight-through (finite scalar quantization, <= log2 L bits;
                                                      Mentzer et al., ICLR 2024, with sigmoid instead of tanh bounding)
    "ste" and "fsq" are deterministic: epsilon is ignored and no noise is added in training or at test time.
    """
    def __init__(
        self, 
        latent_size, 
        epsilon_per_dimension = 0.2,
        using_heaviside = False,
        adding_noise_in_test = False,
        bottleneck_type = "qb",
        fsq_levels = 4
    ):
        super().__init__()
        assert bottleneck_type in BOTTLENECK_TYPES, bottleneck_type
        assert fsq_levels >= 2
        self.bottleneck_type = bottleneck_type
        self.fsq_levels = int(fsq_levels)
        self.epsilon = epsilon_per_dimension
        self.latent_size = latent_size
        self._using_heaviside = using_heaviside
        self._adding_noise_in_test = adding_noise_in_test
        self.sigmoid = torch.nn.Sigmoid()
        self.laplace = torch.distributions.laplace.Laplace(0., 1. / (epsilon_per_dimension+1.0e-20))
        self.relu = torch.nn.ReLU()

    @property
    def using_heaviside(self):
        return self._using_heaviside
    
    @using_heaviside.setter
    def using_heaviside(self, value):
        assert isinstance(value, bool)
        self._using_heaviside = value

    @property
    def adding_noise_in_test(self):
        return self._adding_noise_in_test
    
    @adding_noise_in_test.setter
    def adding_noise_in_test(self, value):
        assert isinstance(value, bool)
        self._adding_noise_in_test = value

    def forward(self, x):

        if 0 == self.epsilon:
            return {"x":x, 
                    "expected_firing_rate":torch.zeros_like(x).mean(dim=1), 
                    "real_firing_rate":torch.zeros_like(x).mean(dim=1)
                    }

        # asserts
        assert x.dim() == 2
        assert x.shape[1] == self.latent_size

        if self.bottleneck_type != "qb":
            return self._forward_alternative(x)

        # clip into [0,1] by sigmoid
        x = torch.sigmoid(x)
        
        # unnoised_x
        unnoised_x = x # .clone()

        # record real neuron firing rate
        real_firing_rate = torch.where(x > 0.5, 1.0, 0.0).mean(dim=1)
        
        # quasi-binarize (1-bit information bottle-neck) by Laplace mechanism
        # using reparametrization trick?? <- no meaning because the probability distribution to be sampled is not dependent upon any network parameter
        if self.training or self.adding_noise_in_test:
            x = x + self.laplace.sample(x.shape).to(x.device)

        # expected firing rate (differentiatable!)        
        expected_firing_rate = torch.mean(x, dim=1)

        # heavisided (binarized) result (undifferntiatable)
        if(self.using_heaviside):
            x = torch.where(x > 0.5, 1.0, 0.0)

        return {
            "x": x, 
            "unnoised_x": unnoised_x,
            "expected_firing_rate": expected_firing_rate,
            "real_firing_rate": real_firing_rate
        }

    def _noise_active(self):
        return self.training or self.adding_noise_in_test

    def _forward_alternative(self, h):
        t = self.bottleneck_type
        if t == "unbounded":
            unnoised_x = h
            x = h + self.laplace.sample(h.shape).to(h.device) if self._noise_active() else h
            real_firing_rate = torch.where(unnoised_x > 0.0, 1.0, 0.0).mean(dim=1)
        elif t == "hash":
            unnoised_x = torch.sigmoid(h)
            x = torch.sigmoid(h + self.laplace.sample(h.shape).to(h.device)) if self._noise_active() else unnoised_x
            real_firing_rate = torch.where(unnoised_x > 0.5, 1.0, 0.0).mean(dim=1)
        else:
            unnoised_x = torch.sigmoid(h)
            if t == "ste":
                q = torch.where(unnoised_x > 0.5, 1.0, 0.0)
            else:  # fsq
                L1 = self.fsq_levels - 1
                q = torch.round(unnoised_x * L1) / L1
            x = unnoised_x + (q - unnoised_x).detach()       # straight-through estimator
            real_firing_rate = torch.where(unnoised_x > 0.5, 1.0, 0.0).mean(dim=1)

        expected_firing_rate = torch.mean(x, dim=1)
        if self.using_heaviside:                             # optional binarized readout, as for "qb"
            x = torch.where(x > (0.0 if t == "unbounded" else 0.5), 1.0, 0.0)

        return {
            "x": x,
            "unnoised_x": unnoised_x,
            "expected_firing_rate": expected_firing_rate,
            "real_firing_rate": real_firing_rate
        }
