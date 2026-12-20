# SPDX-License-Identifier: Apache-2.0
"""Read a Rattle difference mask using the expected layer layout."""

from hashlib import sha256
import struct

from .packet import layer, size


def explain(mask, candidate, widths, *, limit=16):
    """Summarize every changed bit and locate the first 'limit' changed bytes.

    The Rattle output determines the difference. Parameter names and decoded
    numbers in this report are host annotations. Offsets omit outer envelopes.
    """
    if len(mask) != len(candidate) or len(widths) < 2 or not 0 <= limit <= 4096:
        raise ValueError("invalid mask, network shape or report limit")
    expected = bytes(a ^ b for a, b in zip(mask, candidate, strict=True))
    items = []
    count = bits = start = 0
    for number, (k, n) in enumerate(zip(widths, widths[1:]), 1):
        end = start + size(k, n)
        # Use the replayed header, even when the submitted header was edited.
        layer(expected[start:end], k, n)
        for i in range(start, end):
            value = mask[i]
            if value == 0:
                continue
            bits += value.bit_count()
            count += 1
            if len(items) == limit:
                continue
            item = {
                "byte_offset": i, "mask": f"{value:08b}",
                "expected_byte": f"{expected[i]:08b}", "submitted_byte": f"{candidate[i]:08b}",
                "layer": number, "field": "header",
            }
            if i >= start + 10:
                index, byte = divmod(i - start - 10, 8)
                row, col = divmod(index, n)
                item["field"] = "bias" if row == k else "weight"
                if row < k:
                    item["input"] = row
                item["output"] = col
                item["bits_in_value"] = [8 * byte + b for b in range(8) if value & (1 << b)]
                # Strings also handle arbitrary candidate bits, including a NaN.
                item["expected_value"] = repr(struct.unpack_from("<d", expected, i-byte)[0])
                item["submitted_value"] = repr(struct.unpack_from("<d", candidate, i-byte)[0])
            items.append(item)
        start = end
    if len(mask) != start:
        raise ValueError("mask length does not match the expected layers")
    return {
        "match": count == 0, "size": len(mask), "changed_bits": bits, "changed_bytes": count,
        "changes": items, "omitted_bytes": count - len(items),
        "expected_sha256": sha256(expected).hexdigest(),
        "submitted_sha256": sha256(candidate).hexdigest(), "mask_sha256": sha256(mask).hexdigest(),
    }
