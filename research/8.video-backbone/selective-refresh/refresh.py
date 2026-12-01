"""C1 actual halo-patch prefix computation; established caching, no novelty claim."""
from collections import defaultdict
import math

import torch
import torch.nn.functional as F


class Refresh:
    tile = 32
    halo = 4

    def __init__(self, net, route="delta"):
        assert route in ("delta", "cycle")
        assert not net.training and not any(p.requires_grad for p in net.parameters())
        self.net, self.route = net, route
        self.reset()

    def reset(self):
        self.body = self.reference = None
        self.ages = []
        self.t = 0
        self.work = dict(dense_prefix_frames=0, partial_frame_steps=0,
                         partial_prefix_patches=0, prefix_pixels=0, readout_frames=0,
                         readout_pixels=0, Conv_MAC=0)

    def prefix(self, image, partial=False):
        n, _, h, w = image.shape
        self.work["prefix_pixels"] += n*h*w
        self.work["Conv_MAC"] += 3492*n*h*w
        self.work["partial_prefix_patches" if partial else "dense_prefix_frames"] += n
        return self.net.body(self.net.head(image))

    def readout(self, body):
        n, _, h, w = body.shape
        self.work["readout_frames"] += n
        self.work["readout_pixels"] += n*h*w
        self.work["Conv_MAC"] += n*(336*h*w+144)
        channel = self.net.att(body)
        spatial = self.net.att1((channel*body).max(1, keepdim=True).values)
        return self.net.tail((spatial*channel)*body)

    def descriptors(self, image):
        _, _, h, w = image.shape
        assert h % self.tile == w % self.tile == 0
        pooled = F.avg_pool2d(image, 4, 4)[0]
        return pooled.reshape(3, h//32, 8, w//32, 8).permute(1, 3, 0, 2, 4).reshape(-1, 3, 8, 8)

    def tiles(self, image):
        h, w = image.shape[-2:]
        return [(y, x, y+32, x+32) for y in range(0, h, 32) for x in range(0, w, 32)]

    def refresh(self, image, indices):
        """Clipped crop at true frame borders preserves intermediate zero padding."""
        h, w = image.shape[-2:]
        tiles = self.tiles(image)
        assert len(set(indices)) == len(indices) and all(0 <= i < len(tiles) for i in indices)
        groups = defaultdict(list)
        for i in indices:
            y, x, y1, x1 = tiles[i]
            a, b, c, d = max(0, y-4), max(0, x-4), min(h, y1+4), min(w, x1+4)
            groups[c-a, d-b].append((i, a, b, c, d))
        for key in sorted(groups):
            entries = groups[key]
            patches = torch.cat([image[:, :, a:c, b:d] for _, a, b, c, d in entries])
            values = self.prefix(patches, partial=True)
            for j, (i, a, b, _, _) in enumerate(entries):
                y, x, y1, x1 = tiles[i]
                self.body[:, :, y:y1, x:x1].copy_(values[j:j+1, :, y-a:y1-a, x-b:x1-b])

    def step(self, image):
        assert image.ndim == 4 and image.shape[:2] == (1, 3)
        assert image.dtype == torch.float32 and image.device.type == "cpu"
        assert image.shape[-2] % 32 == image.shape[-1] % 32 == 0
        count = len(self.tiles(image))
        take = math.ceil(count/4)
        descriptor = self.descriptors(image) if self.route == "delta" else None
        if self.body is None:
            self.body = self.prefix(image).detach().clone()
            self.reference = descriptor.detach().clone() if descriptor is not None else None
            indices, scores, self.ages = list(range(count)), None, [0]*count
        else:
            assert self.body.shape == (1, 12, *image.shape[-2:])
            if self.route == "delta":
                score = (descriptor-self.reference).square().mean((1, 2, 3))
                scores = score.tolist()
                indices = sorted(range(count), key=lambda i: (-scores[i], i))[:take]
            else:
                scores = None
                indices = [((self.t-1)*take+i) % count for i in range(take)]
            self.refresh(image, indices)
            self.work["partial_frame_steps"] += 1
            if self.reference is not None:
                self.reference[indices] = descriptor[indices]
            chosen = set(indices)
            self.ages = [0 if i in chosen else age+1 for i, age in enumerate(self.ages)]
        output = self.readout(self.body)
        record = dict(t=self.t, selected=indices, scores=scores, ages=list(self.ages),
                      selected_fraction=len(indices)/count)
        self.t += 1
        return output, record

    def state_bytes(self):
        tensors = [self.body, self.reference]
        return sum(v.untyped_storage().nbytes() for v in tensors if v is not None)


def rgb_refresh(previous, current, indices):
    """Mechanism control uses a genuinely computed full current F0 prediction."""
    if previous is None:
        return current.detach().clone()
    h, w = current.shape[-2:]
    tiles = [(y, x) for y in range(0, h, 32) for x in range(0, w, 32)]
    for i in indices:
        y, x = tiles[i]
        previous[:, :, y:y+32, x:x+32].copy_(current[:, :, y:y+32, x:x+32])
    return previous
