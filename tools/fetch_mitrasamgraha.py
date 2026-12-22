"""Fetch Mitrasamgraha (https://github.com/dharmamitra/mitrasamgraha-dataset) at a pinned commit into downloads/.

The repository has no LICENSE file or README. The paper (arXiv 2601.07314) describes a CC BY-SA 4.0 subset and
pairs under BY-NC-ND, split here into data/train/cc-by-sa and data/train/cc-by-nc-nd; data/test is not labelled.
Use it locally and do not commit or redistribute any of its text."""
import subprocess

from grantha_evals import mitrasamgraha


def main():
    repo = mitrasamgraha.ROOT_DIR
    repo.mkdir(parents=True, exist_ok=True)

    def git(*args):
        subprocess.run(["git", "-C", str(repo), *args], check=True)

    git("init", "-q")
    git("fetch", "-q", "--depth", "1", mitrasamgraha.URL, mitrasamgraha.COMMIT)
    git("checkout", "-q", mitrasamgraha.COMMIT)
    print(repo)


if __name__ == "__main__":
    main()
