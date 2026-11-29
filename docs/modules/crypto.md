# Module explained: `stegosentinel/crypto.py` — the encryption layer

**Owner:** Mohammad Ibrahim Salman · **Used by:** `stegokit/api.py`

## Why encrypt before hiding?

Steganography hides the *existence* of a message; encryption hides its
*content*. We need both:

1. If the stego image is discovered (e.g. by StegoScan), the attacker learns
   that something is hidden but **cannot read it** without the passphrase.
2. Ciphertext looks like uniformly random bits. Plain text has structure
   (ASCII bytes have bit 7 = 0, etc.), and that structure would leak into the
   LSB plane and make detection easier.
3. GCM is *authenticated*: extraction can tell "right key, intact image" apart
   from "wrong key" or "someone modified the pixels".

## The pieces

| step | algorithm | parameters | why |
|---|---|---|---|
| compress | zlib level 9 | only kept if it shrinks the data | fewer bits to hide ⇒ lower embedding rate ⇒ harder to detect |
| key derivation | **Argon2id** (default) | t=3, m=64 MiB, p=4, 16-byte random salt | memory-hard: brute-forcing passphrases on GPUs is expensive |
| | PBKDF2-HMAC-SHA256 (fallback) | 600,000 iterations | standard, no extra dependency |
| encryption | **AES-256-GCM** | 96-bit random nonce, 128-bit tag | confidentiality + integrity in one primitive |

## Packet format

```
offset  size  field
0       1     version (=1)
1       1     kdf_id  (1 = PBKDF2, 2 = Argon2id)
2       16    salt
18      12    nonce
30      n+16  AES-GCM ciphertext || tag
```

The 30-byte header is passed to GCM as **associated data**: it is not
encrypted (the receiver needs the salt and nonce to decrypt), but any change
to it makes the tag check fail. Total overhead: **46 bytes**.

Inside the ciphertext the plaintext is `flags(1) | name_len(2) | filename | data`
so the original file name is restored on extraction (and stays secret).

## Security notes

* A fresh salt and nonce per message ⇒ hiding the same file twice with the
  same passphrase gives completely different bits (tested in
  `tests/test_crypto.py::test_fresh_salt_and_nonce_each_time`).
* Nonce reuse is impossible in practice: a new key is derived for every message
  (new salt), and the nonce is random as well.
