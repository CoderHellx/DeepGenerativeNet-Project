"""Fetch only the photos and masks we use, not the whole 2.9 GB archive.

The official Google Drive file (linked from the dataset's GitHub page) is often
over its download quota. If the official zip is in data/celebamask_hq, it is
used. Otherwise single members are read from an unmodified copy of the archive
on Hugging Face with HTTP range requests. Only .jpg, .png and .txt are read.
"""

import io
import urllib.request
import zipfile

from .real_faces import CLASSES, ZIP, select

MIRROR = "https://huggingface.co/datasets/liusq/CelebAMask-HQ/resolve/main/CelebAMask-HQ.zip"


class RangeFile(io.RawIOBase):
    def __init__(self, url):
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as r:
            self.url, self.size = r.url, int(r.headers["Content-Length"])
        self.pos = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def readinto(self, buffer):
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(buffer), self.size) - 1
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(request, timeout=60) as r:
            assert r.status == 206, "server ignored the range request"
            data = r.read()
        buffer[: len(data)] = data
        self.pos += len(data)
        return len(data)


def main(count=32):
    if ZIP.exists():
        print("already there:", ZIP)
        return
    ZIP.parent.mkdir(parents=True, exist_ok=True)
    anno = "CelebAMask-HQ/CelebAMask-HQ-attribute-anno.txt"
    source = zipfile.ZipFile(io.BufferedReader(RangeFile(MIRROR), 1 << 20))
    names = set(source.namelist())
    print(len(names), "files; types:", {n.rsplit(".", 1)[-1] for n in names if not n.endswith("/")}, flush=True)
    part = ZIP.with_suffix(".part")
    with zipfile.ZipFile(part, "w") as z:
        z.writestr(anno, source.read(anno))
    chosen = select(count, path=part)
    with zipfile.ZipFile(part, "a") as z:
        for i in chosen:
            wanted = [f"CelebAMask-HQ/CelebA-HQ-img/{i}.jpg"] + [
                f"CelebAMask-HQ/CelebAMask-HQ-mask-anno/{i // 2000}/{i:05d}_{c}.png" for c in CLASSES]
            for name in wanted:
                if name in names:
                    z.writestr(name, source.read(name))  # zipfile checks the CRC
    part.rename(ZIP)
    print("photos:", chosen)


if __name__ == "__main__":
    main()
