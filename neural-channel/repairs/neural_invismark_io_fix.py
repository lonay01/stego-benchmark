"""Read InvisMark Clean carriers from the existing, hash-verified SSD cache.

No image is re-encoded, rounded, resized or regenerated. The frozen Clean
comparison, blind metadata, decoder and result writer remain unchanged.
All other methods delegate directly to the previous recovery entry point.
"""

import argparse
from contextlib import nullcontext
import errno
import hashlib
import json
import os
from pathlib import Path
import time
from unittest.mock import patch


VERSION = "invismark-carrier-cache-v1"
ENTRYPOINT = "neural_invismark_io_fix"
HASH_ENV = "WMBENCH_INVISMARK_IO_FIX_SHA256"
VIDEOSEAL_FIX_SHA256 = "11cf3a99bac14c53c5f87ee4d3624bcb1d833867f5d8292b719910712afda674"
BASE_ZIP_SHA256 = "5b70653cf2fb7b23d6ff1b8585aa1b684808ba311d956cf5fc20da4b6a6311e2"
RETRYABLE = {errno.ENOENT, errno.EIO, errno.EAGAIN, errno.ETIMEDOUT, errno.ESTALE}
RETRY_DELAYS = (1, 2, 4)


def module_sha256():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def verified_carrier(job, case):
    """Reuse prepare_geometry's exact PNG, or copy the original bytes once.

    A missing source can be transient on Drive/FUSE. Retry that read at most
    four times; persistent absence remains an error. Never accept a different
    hash or overwrite an existing damaged cache entry.
    """
    from wmbench.io import atomic_bytes
    from wmbench_full_payload.storage import EvidenceError, inside

    if job["model"]["id"] != "invismark" or case["method"] != "invismark":
        raise EvidenceError("Carrier-cache recovery is restricted to InvisMark")
    expected = case["carrier_sha256"]
    if (not isinstance(expected, str) or len(expected) != 64
            or any(c not in "0123456789abcdef" for c in expected)):
        raise EvidenceError("Invalid saved carrier SHA-256")
    source = inside(Path(job["bank"]), case["output"])
    target = inside(Path(job["slot"]) / "tmp/neural-inputs", case["id"] + ".png")

    def verify(data):
        if hashlib.sha256(data).hexdigest() != expected:
            raise EvidenceError("InvisMark carrier SHA-256 mismatch; no file was substituted")

    try:
        data = target.read_bytes()
    except FileNotFoundError:
        for attempt in range(len(RETRY_DELAYS) + 1):
            if time.time() >= job["deadline"]:
                raise TimeoutError("Session budget reached before InvisMark carrier read")
            try:
                data = source.read_bytes()
                break
            except OSError as error:
                if error.errno not in RETRYABLE or attempt == len(RETRY_DELAYS):
                    raise
                delay = RETRY_DELAYS[attempt]
                if time.time() + delay >= job["deadline"]:
                    raise TimeoutError("Session budget reached during InvisMark carrier retry") from error
                print(f"INVISMARK SOURCE READ: retry {attempt + 1}/3 after "
                      f"{type(error).__name__}; original PNG and results unchanged", flush=True)
                time.sleep(delay)
        verify(data)
        # A competing writer is not expected in a single leased model slot.
        # Still refuse to overwrite a newly appeared conflicting entry.
        if target.exists():
            verify(target.read_bytes())
        else:
            atomic_bytes(target, data)
        verify(target.read_bytes())
    else:
        verify(data)
    return target


def clean_wrapper(original):
    """Redirect only the carrier lookup; execute the original Clean function.

    The worker is single-threaded. The scoped path override is restored even
    when extraction fails. In particular, decoder_metadata still resolves
    against the bank and is checked by the unchanged blind_metadata function.
    """
    def check(job, adapter, case, record):
        if job.get("model", {}).get("id") != "invismark" or case["method"] != "invismark":
            return original(job, adapter, case, record)
        from wmbench_neural import decode

        carrier = verified_carrier(job, case)
        original_inside = decode.inside

        def carrier_only(root, relative):
            if Path(root) == Path(job["bank"]) and relative == case["output"]:
                return carrier
            return original_inside(root, relative)

        with patch.object(decode, "inside", carrier_only):
            return original(job, adapter, case, record)

    return check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "validate", "prepare", "quality",
        "geometry", "controls", "generate", "decode", "report"))
    parser.add_argument("--settings", type=Path, required=True)
    args = parser.parse_args()
    checksum = module_sha256()
    if os.environ.get(HASH_ENV) != checksum:
        raise RuntimeError("InvisMark recovery checksum absent or changed; rerun the repair cell")
    import neural_videoseal_download_fix as previous
    import neural_sdxl_identity_fix as identity

    if (previous.file_sha256(previous.__file__) != VIDEOSEAL_FIX_SHA256
            or os.environ.get(previous.HASH_ENV) != VIDEOSEAL_FIX_SHA256):
        raise RuntimeError("Previous VideoSeal recovery checksum changed; resume refused")
    settings = json.loads(args.settings.read_text(encoding="utf-8"))
    scope = nullcontext()
    if args.action in {"controls", "decode"} and settings["model"]["id"] == "invismark":
        from wmbench_full_payload.storage import freeze
        from wmbench_neural import decode

        freeze(Path(settings["results"]) / "_repairs" / VERSION / "repair.json", dict(
            repair=VERSION, repair_sha256=checksum, base_zip_sha256=BASE_ZIP_SHA256,
            previous_overlay_sha256=VIDEOSEAL_FIX_SHA256,
            scope="InvisMark Clean carrier I/O only; exact original PNG SHA-256 required; "
                  "no changed weights, messages, attacks, Clean comparisons or saved results"))
        print("INVISMARK CLEAN: verified local carrier cache; original Clean checks remain enabled", flush=True)
        scope = patch.object(decode, "check_clean", clean_wrapper(decode.check_clean))
    original_redirect = identity.redirect_child

    def redirect(command, env, expected_sha256):
        forwarded, child_env = original_redirect(command, env, expected_sha256)
        if forwarded is not command:
            child_env = {**child_env, HASH_ENV: checksum}
        return forwarded, child_env

    # The previous entry point supplies its own checksum and the SDXL overlay.
    # Propagate this outer entry point through the existing process guard too.
    with patch.object(previous, "ENTRYPOINT", ENTRYPOINT), \
            patch.object(identity, "redirect_child", redirect), scope:
        previous.main()


if __name__ == "__main__":
    main()
