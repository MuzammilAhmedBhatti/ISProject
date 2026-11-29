# Module explained: `stegokit/methods.py` + `stegokit/api.py`, the embedding methods

**Owner:** Mohammad Ibrahim Salman · **Used by:** CLI, GUI, `stegoscan/dataset.py`

## The LSB idea in one picture

A pixel value such as 154 is `1001101`**`0`** in binary. Changing the last bit
(the *least significant bit*, LSB) turns it into 155. That is a change of
1/255 in brightness, which the eye cannot see. A 256×256 grayscale image has
65,536 LSBs, so it holds about 8 KB. An RGB image holds 3 bits per pixel.

## The three methods

| method | which samples | how a bit is written | what changes statistically |
|---|---|---|---|
| `seq` | 0, 1, 2, … (top-left, row by row) | **replace** the LSB | pairs (2k, 2k+1) equalise, and only at the top of the image |
| `random` | key-seeded random permutation | **replace** the LSB | pairs equalise, spread over the whole image |
| `lsbm` | key-seeded random permutation | if the LSB is wrong, add **+1 or −1** at random | only a little extra noise; pairs do *not* equalise |

Each method is harder to detect than the one before it. The evaluation
measures exactly how much harder.

### Why LSB matching is harder to detect

LSB replacement is asymmetric: an even value can only go *up* (154→155), an odd
value can only go *down* (155→154). This leaves a fingerprint in the
histogram, and both the chi-square test and RS analysis are built to find it.
LSB matching picks the direction at random (155 can become 154 *or* 156), so
the fingerprint is gone. What is left is a small increase in high-frequency
noise, which only a trained model can pick up.

### Key-seeded positions

For `random` and `lsbm` the visiting order is a permutation of all sample
indices, produced by NumPy's PCG64 generator. Its 64-bit seed comes from
PBKDF2-HMAC-SHA256 of the passphrase (200k iterations, fixed
application salt). The salt has to be fixed because the extractor must find
the positions *before* it can read anything out of the image. The payload
itself is still protected by the salted Argon2id/AES-GCM layer
(see [crypto.md](crypto.md)).

## Bit-stream framing (`api.py`)

```
[ 32-bit big-endian length L ][ L bytes: AES-GCM packet ]
```

The stream is written in the method's sample order. To extract, the tool reads
32 bits, checks that L is plausible, reads L bytes and decrypts them. If no
method is given, the sequential and key-seeded orders are both tried.
`random` and `lsbm` read back the same way: in both cases the LSB *is* the bit.

## Image handling (`imageio.py`)

* Grayscale (`L`) and `RGB` are embedded directly. Alpha in `RGBA` is kept
  unchanged. Palette and other modes are converted to RGB.
* Output **must be lossless** (PNG/BMP/TIFF/PGM). `save_carrier` refuses `.jpg`
  because JPEG re-compression rewrites every LSB.
* Embedding rate = embedded bits ÷ samples (bits per pixel for gray, bits per
  channel value for RGB).

## Tests

`tests/test_stegokit.py`: round trip for every method × {RGB, gray, RGBA};
a wrong key fails; one flipped LSB is caught by the tag; changes are at most ±1;
alpha is preserved; the capacity limit is enforced; lossy output is refused;
LSBM stays inside 0..255.
