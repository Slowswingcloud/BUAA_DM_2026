"""Small normal-only neural detectors shared across vector representations.

These are controlled local baselines, not exact replications of named papers.
"""
import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler


class NeuralVectorDetector:
    def __init__(self, kind='denoising_ae', scale='standard', latent=3, seed=2026, epochs=100):
        self.kind, self.scale, self.latent, self.seed, self.epochs = kind, scale, latent, seed, epochs

    def fit(self, x):
        import torch
        from torch import nn
        torch.manual_seed(self.seed)
        torch.set_num_threads(2)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.scaler = StandardScaler() if self.scale == 'standard' else RobustScaler()
        z = self.scaler.fit_transform(x).astype(np.float32)
        # Bound only training gradients, not query values: anomalous extremes remain visible.
        self.clip = np.quantile(np.abs(z), .995, axis=0).clip(3, 100)
        tensor = torch.tensor(np.clip(z, -self.clip, self.clip), device=device)
        d = x.shape[1]
        hidden = min(128, max(32, d*2))
        encoder = nn.Sequential(nn.Linear(d, hidden, bias=False), nn.LeakyReLU(.1),
                                nn.Linear(hidden, self.latent, bias=False))
        decoder = nn.Sequential(nn.Linear(self.latent, hidden), nn.LeakyReLU(.1), nn.Linear(hidden, d))
        encoder, decoder = encoder.to(device), decoder.to(device)
        optimizer = torch.optim.Adam(list(encoder.parameters())+list(decoder.parameters()), lr=1e-3, weight_decay=1e-5)
        g = torch.Generator(device=device).manual_seed(self.seed)
        for epoch in range(self.epochs):
            order = torch.randperm(len(tensor), generator=g, device=device)
            for start in range(0, len(tensor), 128):
                batch = tensor[order[start:start+128]]
                noisy = batch + .1*torch.randn(batch.shape, generator=g, device=device)
                mask = torch.rand(batch.shape, generator=g, device=device) > .10
                prediction = decoder(encoder(noisy*mask))
                loss = (prediction-batch).square().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        self.center = None
        if self.kind == 'deep_svdd':
            with torch.no_grad():
                center = encoder(tensor).mean(dim=0)
                center = torch.where(center.abs()<.1, torch.where(center>=0,.1,-.1),center)
            optimizer = torch.optim.Adam(encoder.parameters(),lr=1e-4,weight_decay=1e-5)
            for epoch in range(60):
                order = torch.randperm(len(tensor),generator=g,device=device)
                for start in range(0,len(tensor),128):
                    batch = tensor[order[start:start+128]]
                    loss = (encoder(batch)-center).square().sum(dim=1).mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
            self.center = center.cpu().numpy()
        self.encoder, self.decoder = encoder.eval().cpu(), decoder.eval().cpu()
        self.input_dim = d
        return self

    def score(self,x):
        import torch
        z = torch.tensor(self.scaler.transform(x).astype(np.float32))
        with torch.inference_mode():
            latent = self.encoder(z)
            if self.kind == 'deep_svdd':
                return (latent-torch.tensor(self.center)).square().sum(dim=1).numpy()
            return (self.decoder(latent)-z).square().mean(dim=1).numpy()
