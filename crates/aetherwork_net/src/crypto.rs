//! Pure-Rust cryptographic primitives for Aetherwork transport security.
//!
//! Implements standard, self-contained primitives with zero external crypto C/Rust dependencies:
//! - **SHA-256** (FIPS 180-4), **HMAC-SHA256** (RFC 2104), and **HKDF-SHA256** (RFC 5869)
//! - **X25519** (RFC 7748) ephemeral Diffie-Hellman key agreement over Curve25519
//! - **ChaCha20-Poly1305** (RFC 8439) Authenticated Encryption with Associated Data (AEAD)
//! - OS CSPRNG entropy via `getrandom` and constant-time tag verification.

use std::io;

/// Fills `buf` with cryptographically secure random bytes from the OS CSPRNG.
pub fn fill_random(buf: &mut [u8]) -> io::Result<()> {
    getrandom::fill(buf).map_err(|e| io::Error::other(format!("CSPRNG failure: {e}")))
}

/// Constant-time byte-slice equality check (prevents timing side channels on MAC tags).
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

// ---------------------------------------------------------------------------
// SHA-256, HMAC-SHA256, HKDF-SHA256
// ---------------------------------------------------------------------------

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// Computes the SHA-256 digest of `data` (FIPS 180-4).
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity((data.len() + 9).div_ceil(64) * 64);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Computes HMAC-SHA256(key, data) (RFC 2104).
pub fn hmac_sha256(key: &[u8], data: &[u8]) -> [u8; 32] {
    let mut k_pad = [0u8; 64];
    if key.len() > 64 {
        let hashed = sha256(key);
        k_pad[..32].copy_from_slice(&hashed);
    } else {
        k_pad[..key.len()].copy_from_slice(key);
    }

    let mut inner = Vec::with_capacity(64 + data.len());
    for &b in &k_pad {
        inner.push(b ^ 0x36);
    }
    inner.extend_from_slice(data);
    let inner_hash = sha256(&inner);

    let mut outer = Vec::with_capacity(64 + 32);
    for &b in &k_pad {
        outer.push(b ^ 0x5c);
    }
    outer.extend_from_slice(&inner_hash);
    sha256(&outer)
}

/// Derives `okm.len()` bytes of key material using HKDF-SHA256 (RFC 5869).
pub fn hkdf_sha256(salt: &[u8], ikm: &[u8], info: &[u8], okm: &mut [u8]) {
    let zero_salt = [0u8; 32];
    let actual_salt = if salt.is_empty() {
        &zero_salt[..]
    } else {
        salt
    };
    let prk = hmac_sha256(actual_salt, ikm);

    let mut prev = Vec::new();
    let mut offset = 0usize;
    let mut counter = 1u8;
    while offset < okm.len() {
        let mut msg = Vec::with_capacity(prev.len() + info.len() + 1);
        msg.extend_from_slice(&prev);
        msg.extend_from_slice(info);
        msg.push(counter);
        let t = hmac_sha256(&prk, &msg);
        let take = (okm.len() - offset).min(32);
        okm[offset..offset + take].copy_from_slice(&t[..take]);
        prev = t.to_vec();
        offset += take;
        counter = counter.wrapping_add(1);
    }
}

// ---------------------------------------------------------------------------
// ChaCha20-Poly1305 AEAD (RFC 8439)
// ---------------------------------------------------------------------------

#[inline]
fn quarter_round(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    state[a] = state[a].wrapping_add(state[b]);
    state[d] ^= state[a];
    state[d] = state[d].rotate_left(16);

    state[c] = state[c].wrapping_add(state[d]);
    state[b] ^= state[c];
    state[b] = state[b].rotate_left(12);

    state[a] = state[a].wrapping_add(state[b]);
    state[d] ^= state[a];
    state[d] = state[d].rotate_left(8);

    state[c] = state[c].wrapping_add(state[d]);
    state[b] ^= state[c];
    state[b] = state[b].rotate_left(7);
}

fn chacha20_init_state(key: &[u8; 32], counter: u32, nonce: &[u8; 12]) -> [u32; 16] {
    let mut state = [0u32; 16];
    state[0] = 0x61707865;
    state[1] = 0x3320646e;
    state[2] = 0x79622d32;
    state[3] = 0x6b206574;
    for i in 0..8 {
        state[4 + i] =
            u32::from_le_bytes([key[i * 4], key[i * 4 + 1], key[i * 4 + 2], key[i * 4 + 3]]);
    }
    state[12] = counter;
    for i in 0..3 {
        state[13 + i] = u32::from_le_bytes([
            nonce[i * 4],
            nonce[i * 4 + 1],
            nonce[i * 4 + 2],
            nonce[i * 4 + 3],
        ]);
    }
    state
}

#[inline]
fn chacha20_block_from_state(state: &[u32; 16]) -> [u8; 64] {
    let mut working = *state;
    for _ in 0..10 {
        quarter_round(&mut working, 0, 4, 8, 12);
        quarter_round(&mut working, 1, 5, 9, 13);
        quarter_round(&mut working, 2, 6, 10, 14);
        quarter_round(&mut working, 3, 7, 11, 15);
        quarter_round(&mut working, 0, 5, 10, 15);
        quarter_round(&mut working, 1, 6, 11, 12);
        quarter_round(&mut working, 2, 7, 8, 13);
        quarter_round(&mut working, 3, 4, 9, 14);
    }

    let mut out = [0u8; 64];
    for i in 0..16 {
        let v = working[i].wrapping_add(state[i]);
        out[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    out
}

fn chacha20_block(key: &[u8; 32], counter: u32, nonce: &[u8; 12]) -> [u8; 64] {
    let state = chacha20_init_state(key, counter, nonce);
    chacha20_block_from_state(&state)
}

fn chacha20_xor(key: &[u8; 32], counter: u32, nonce: &[u8; 12], data: &mut [u8]) {
    let mut state = chacha20_init_state(key, counter, nonce);
    for chunk in data.chunks_mut(64) {
        let stream = chacha20_block_from_state(&state);
        if chunk.len() == 64 {
            for (dst_w, src_w) in chunk
                .as_chunks_mut::<8>()
                .0
                .iter_mut()
                .zip(stream.as_chunks::<8>().0.iter())
            {
                let d = u64::from_ne_bytes(*dst_w);
                let s = u64::from_ne_bytes(*src_w);
                *dst_w = (d ^ s).to_ne_bytes();
            }
        } else {
            for (dst, &s) in chunk.iter_mut().zip(stream.iter()) {
                *dst ^= s;
            }
        }
        state[12] = state[12].wrapping_add(1);
    }
}

/// Streaming Poly1305 one-time authenticator using 26-bit limbs (RFC 8439).
///
/// Allows feeding AAD, zero-padding, ciphertext, and 64-bit lengths without
/// allocating an intermediate concatenation buffer per packet.
struct Poly1305 {
    r0: u64,
    r1: u64,
    r2: u64,
    r3: u64,
    r4: u64,
    s1: u64,
    s2: u64,
    s3: u64,
    s4: u64,
    h0: u64,
    h1: u64,
    h2: u64,
    h3: u64,
    h4: u64,
    k0: u64,
    k1: u64,
    k2: u64,
    k3: u64,
    buf: [u8; 16],
    buf_len: usize,
}

impl Poly1305 {
    fn new(key: &[u8; 32]) -> Self {
        let t0 = u32::from_le_bytes([key[0], key[1], key[2], key[3]]) & 0x0fff_ffff;
        let t1 = u32::from_le_bytes([key[4], key[5], key[6], key[7]]) & 0x0fff_fffc;
        let t2 = u32::from_le_bytes([key[8], key[9], key[10], key[11]]) & 0x0fff_fffc;
        let t3 = u32::from_le_bytes([key[12], key[13], key[14], key[15]]) & 0x0fff_fffc;

        let r0 = (t0 & 0x03ff_ffff) as u64;
        let r1 = (((t0 >> 26) | (t1 << 6)) & 0x03ff_ffff) as u64;
        let r2 = (((t1 >> 20) | (t2 << 12)) & 0x03ff_ffff) as u64;
        let r3 = (((t2 >> 14) | (t3 << 18)) & 0x03ff_ffff) as u64;
        let r4 = (t3 >> 8) as u64;

        Self {
            r0,
            r1,
            r2,
            r3,
            r4,
            s1: r1 * 5,
            s2: r2 * 5,
            s3: r3 * 5,
            s4: r4 * 5,
            h0: 0,
            h1: 0,
            h2: 0,
            h3: 0,
            h4: 0,
            k0: u32::from_le_bytes([key[16], key[17], key[18], key[19]]) as u64,
            k1: u32::from_le_bytes([key[20], key[21], key[22], key[23]]) as u64,
            k2: u32::from_le_bytes([key[24], key[25], key[26], key[27]]) as u64,
            k3: u32::from_le_bytes([key[28], key[29], key[30], key[31]]) as u64,
            buf: [0u8; 16],
            buf_len: 0,
        }
    }

    #[inline]
    fn process_block(&mut self, block: &[u8], len: usize) {
        let mut padded = [0u8; 17];
        padded[..len].copy_from_slice(&block[..len]);
        padded[len] = 1;

        let m0 = u32::from_le_bytes([padded[0], padded[1], padded[2], padded[3]]) as u64;
        let m1 = u32::from_le_bytes([padded[4], padded[5], padded[6], padded[7]]) as u64;
        let m2 = u32::from_le_bytes([padded[8], padded[9], padded[10], padded[11]]) as u64;
        let m3 = u32::from_le_bytes([padded[12], padded[13], padded[14], padded[15]]) as u64;
        let hibit = (padded[16] as u64) << 24;

        self.h0 += m0 & 0x03ff_ffff;
        self.h1 += ((m0 >> 26) | (m1 << 6)) & 0x03ff_ffff;
        self.h2 += ((m1 >> 20) | (m2 << 12)) & 0x03ff_ffff;
        self.h3 += ((m2 >> 14) | (m3 << 18)) & 0x03ff_ffff;
        self.h4 += (m3 >> 8) | hibit;

        let d0 = (self.h0 as u128) * (self.r0 as u128)
            + (self.h1 as u128) * (self.s4 as u128)
            + (self.h2 as u128) * (self.s3 as u128)
            + (self.h3 as u128) * (self.s2 as u128)
            + (self.h4 as u128) * (self.s1 as u128);
        let d1 = (self.h0 as u128) * (self.r1 as u128)
            + (self.h1 as u128) * (self.r0 as u128)
            + (self.h2 as u128) * (self.s4 as u128)
            + (self.h3 as u128) * (self.s3 as u128)
            + (self.h4 as u128) * (self.s2 as u128);
        let d2 = (self.h0 as u128) * (self.r2 as u128)
            + (self.h1 as u128) * (self.r1 as u128)
            + (self.h2 as u128) * (self.r0 as u128)
            + (self.h3 as u128) * (self.s4 as u128)
            + (self.h4 as u128) * (self.s3 as u128);
        let d3 = (self.h0 as u128) * (self.r3 as u128)
            + (self.h1 as u128) * (self.r2 as u128)
            + (self.h2 as u128) * (self.r1 as u128)
            + (self.h3 as u128) * (self.r0 as u128)
            + (self.h4 as u128) * (self.s4 as u128);
        let d4 = (self.h0 as u128) * (self.r4 as u128)
            + (self.h1 as u128) * (self.r3 as u128)
            + (self.h2 as u128) * (self.r2 as u128)
            + (self.h3 as u128) * (self.r1 as u128)
            + (self.h4 as u128) * (self.r0 as u128);

        let mut c = (d0 >> 26) as u64;
        self.h0 = (d0 as u64) & 0x03ff_ffff;
        let d1 = d1 + (c as u128);
        c = (d1 >> 26) as u64;
        self.h1 = (d1 as u64) & 0x03ff_ffff;
        let d2 = d2 + (c as u128);
        c = (d2 >> 26) as u64;
        self.h2 = (d2 as u64) & 0x03ff_ffff;
        let d3 = d3 + (c as u128);
        c = (d3 >> 26) as u64;
        self.h3 = (d3 as u64) & 0x03ff_ffff;
        let d4 = d4 + (c as u128);
        c = (d4 >> 26) as u64;
        self.h4 = (d4 as u64) & 0x03ff_ffff;
        self.h0 += c * 5;
        c = self.h0 >> 26;
        self.h0 &= 0x03ff_ffff;
        self.h1 += c;
    }

    fn update(&mut self, mut data: &[u8]) {
        if self.buf_len > 0 {
            let need = (16 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + need].copy_from_slice(&data[..need]);
            self.buf_len += need;
            data = &data[need..];
            if self.buf_len == 16 {
                let blk = self.buf;
                self.process_block(&blk, 16);
                self.buf_len = 0;
            }
        }
        while data.len() >= 16 {
            self.process_block(&data[..16], 16);
            data = &data[16..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn pad16(&mut self, len: usize) {
        let rem = len % 16;
        if rem != 0 {
            const ZEROS: [u8; 16] = [0u8; 16];
            self.update(&ZEROS[..16 - rem]);
        }
    }

    fn finalize(mut self) -> [u8; 16] {
        if self.buf_len > 0 {
            let blk = self.buf;
            let n = self.buf_len;
            self.process_block(&blk, n);
        }

        let mut c = self.h1 >> 26;
        self.h1 &= 0x03ff_ffff;
        self.h2 += c;
        c = self.h2 >> 26;
        self.h2 &= 0x03ff_ffff;
        self.h3 += c;
        c = self.h3 >> 26;
        self.h3 &= 0x03ff_ffff;
        self.h4 += c;
        c = self.h4 >> 26;
        self.h4 &= 0x03ff_ffff;
        self.h0 += c * 5;
        c = self.h0 >> 26;
        self.h0 &= 0x03ff_ffff;
        self.h1 += c;

        let mut g0 = self.h0 + 5;
        c = g0 >> 26;
        g0 &= 0x03ff_ffff;
        let mut g1 = self.h1 + c;
        c = g1 >> 26;
        g1 &= 0x03ff_ffff;
        let mut g2 = self.h2 + c;
        c = g2 >> 26;
        g2 &= 0x03ff_ffff;
        let mut g3 = self.h3 + c;
        c = g3 >> 26;
        g3 &= 0x03ff_ffff;
        let g4 = (self.h4 + c).wrapping_sub(1 << 26);

        let mask = (g4 >> 63).wrapping_sub(1);
        g0 &= mask;
        g1 &= mask;
        g2 &= mask;
        g3 &= mask;
        let g4 = g4 & mask;
        let inv = !mask;
        self.h0 = (self.h0 & inv) | g0;
        self.h1 = (self.h1 & inv) | g1;
        self.h2 = (self.h2 & inv) | g2;
        self.h3 = (self.h3 & inv) | g3;
        self.h4 = (self.h4 & inv) | g4;

        let f0 = ((self.h0 | (self.h1 << 26)) as u32) as u64;
        let f1 = (((self.h1 >> 6) | (self.h2 << 20)) as u32) as u64;
        let f2 = (((self.h2 >> 12) | (self.h3 << 14)) as u32) as u64;
        let f3 = (((self.h3 >> 18) | (self.h4 << 8)) as u32) as u64;

        let mut acc = f0 + self.k0;
        let out0 = acc as u32;
        acc = (acc >> 32) + f1 + self.k1;
        let out1 = acc as u32;
        acc = (acc >> 32) + f2 + self.k2;
        let out2 = acc as u32;
        acc = (acc >> 32) + f3 + self.k3;
        let out3 = acc as u32;

        let mut tag = [0u8; 16];
        tag[0..4].copy_from_slice(&out0.to_le_bytes());
        tag[4..8].copy_from_slice(&out1.to_le_bytes());
        tag[8..12].copy_from_slice(&out2.to_le_bytes());
        tag[12..16].copy_from_slice(&out3.to_le_bytes());
        tag
    }
}

fn poly1305_aead_tag(otk: &[u8; 32], aad: &[u8], ct: &[u8]) -> [u8; 16] {
    let mut mac = Poly1305::new(otk);
    mac.update(aad);
    mac.pad16(aad.len());
    mac.update(ct);
    mac.pad16(ct.len());
    mac.update(&(aad.len() as u64).to_le_bytes());
    mac.update(&(ct.len() as u64).to_le_bytes());
    mac.finalize()
}

/// Encrypts `plaintext` into `out` (`ciphertext || 16-byte tag`), reusing `out`'s capacity.
pub fn chacha20_poly1305_seal_into(
    key: &[u8; 32],
    nonce: &[u8; 12],
    aad: &[u8],
    plaintext: &[u8],
    out: &mut Vec<u8>,
) {
    let block0 = chacha20_block(key, 0, nonce);
    let mut otk = [0u8; 32];
    otk.copy_from_slice(&block0[..32]);

    out.clear();
    out.reserve(plaintext.len() + 16);
    out.extend_from_slice(plaintext);
    chacha20_xor(key, 1, nonce, out);
    let tag = poly1305_aead_tag(&otk, aad, out);
    out.extend_from_slice(&tag);
}

/// Encrypts `plaintext` with ChaCha20-Poly1305 (RFC 8439), returning `ciphertext || 16-byte tag`.
pub fn chacha20_poly1305_seal(
    key: &[u8; 32],
    nonce: &[u8; 12],
    aad: &[u8],
    plaintext: &[u8],
) -> Vec<u8> {
    let mut out = Vec::new();
    chacha20_poly1305_seal_into(key, nonce, aad, plaintext, &mut out);
    out
}

/// Verifies and decrypts `ct_and_tag` into `out`, returning `false` on authentication failure.
pub fn chacha20_poly1305_open_into(
    key: &[u8; 32],
    nonce: &[u8; 12],
    aad: &[u8],
    ct_and_tag: &[u8],
    out: &mut Vec<u8>,
) -> bool {
    if ct_and_tag.len() < 16 {
        return false;
    }
    let split = ct_and_tag.len() - 16;
    let (ct, tag) = (&ct_and_tag[..split], &ct_and_tag[split..]);

    let block0 = chacha20_block(key, 0, nonce);
    let mut otk = [0u8; 32];
    otk.copy_from_slice(&block0[..32]);

    let expected_tag = poly1305_aead_tag(&otk, aad, ct);
    if !constant_time_eq(&expected_tag, tag) {
        return false;
    }

    out.clear();
    out.extend_from_slice(ct);
    chacha20_xor(key, 1, nonce, out);
    true
}

/// Verifies and decrypts `ct_and_tag` (`ciphertext || 16-byte tag`) with ChaCha20-Poly1305.
pub fn chacha20_poly1305_open(
    key: &[u8; 32],
    nonce: &[u8; 12],
    aad: &[u8],
    ct_and_tag: &[u8],
) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    if chacha20_poly1305_open_into(key, nonce, aad, ct_and_tag, &mut out) {
        Some(out)
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// X25519 Ephemeral Key Exchange (RFC 7748)
// ---------------------------------------------------------------------------

type Fe = [i64; 16];

const FE_ZERO: Fe = [0; 16];
const FE_ONE: Fe = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
const FE_121665: Fe = [0xdb41, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

fn fe_carry(o: &mut Fe) {
    for i in 0..16 {
        o[i] += 1 << 16;
        let c = o[i] >> 16;
        let next = (i + 1) & 15;
        o[next] += (c - 1) * if i == 15 { 38 } else { 1 };
        o[i] -= c << 16;
    }
}

fn fe_cswap(p: &mut Fe, q: &mut Fe, bit: u8) {
    let c = !((bit as i64).wrapping_sub(1));
    for i in 0..16 {
        let t = c & (p[i] ^ q[i]);
        p[i] ^= t;
        q[i] ^= t;
    }
}

fn fe_add(a: &Fe, b: &Fe) -> Fe {
    let mut out = FE_ZERO;
    for i in 0..16 {
        out[i] = a[i] + b[i];
    }
    out
}

fn fe_sub(a: &Fe, b: &Fe) -> Fe {
    let mut out = FE_ZERO;
    for i in 0..16 {
        out[i] = a[i] - b[i];
    }
    out
}

fn fe_mul(a: &Fe, b: &Fe) -> Fe {
    let mut t = [0i64; 31];
    for i in 0..16 {
        for j in 0..16 {
            t[i + j] += a[i] * b[j];
        }
    }
    for i in 0..15 {
        t[i] += 38 * t[i + 16];
    }
    let mut out = FE_ZERO;
    out.copy_from_slice(&t[..16]);
    fe_carry(&mut out);
    fe_carry(&mut out);
    out
}

fn fe_inv(z: &Fe) -> Fe {
    let mut c = *z;
    for a in (0..=253).rev() {
        c = fe_mul(&c, &c);
        if a != 2 && a != 4 {
            c = fe_mul(&c, z);
        }
    }
    c
}

fn fe_from_bytes(bytes: &[u8; 32]) -> Fe {
    let mut out = FE_ZERO;
    for i in 0..16 {
        out[i] = (bytes[2 * i] as i64) + ((bytes[2 * i + 1] as i64) << 8);
    }
    out[15] &= 0x7fff;
    out
}

fn fe_to_bytes(n: &Fe) -> [u8; 32] {
    let mut t = *n;
    fe_carry(&mut t);
    fe_carry(&mut t);
    fe_carry(&mut t);
    let mut m = FE_ZERO;
    for _ in 0..2 {
        m[0] = t[0] - 0xffed;
        for i in 1..15 {
            m[i] = t[i] - 0xffff - ((m[i - 1] >> 16) & 1);
            m[i - 1] &= 0xffff;
        }
        m[15] = t[15] - 0x7fff - ((m[14] >> 16) & 1);
        let b = ((m[15] >> 16) & 1) as u8;
        m[14] &= 0xffff;
        fe_cswap(&mut t, &mut m, 1 - b);
    }
    let mut out = [0u8; 32];
    for i in 0..16 {
        out[2 * i] = (t[i] & 0xff) as u8;
        out[2 * i + 1] = ((t[i] >> 8) & 0xff) as u8;
    }
    out
}

/// Computes `X25519(scalar, u_coord)` per RFC 7748.
pub fn x25519(scalar: [u8; 32], u_coord: [u8; 32]) -> [u8; 32] {
    let mut z = scalar;
    z[0] &= 248;
    z[31] = (z[31] & 127) | 64;

    let x = fe_from_bytes(&u_coord);
    let mut a = FE_ONE;
    let mut b = x;
    let mut c = FE_ZERO;
    let mut d = FE_ONE;

    for i in (0..=254).rev() {
        let r = (z[i >> 3] >> (i & 7)) & 1;
        fe_cswap(&mut a, &mut b, r);
        fe_cswap(&mut c, &mut d, r);

        let e = fe_add(&a, &c);
        a = fe_sub(&a, &c);
        c = fe_add(&b, &d);
        b = fe_sub(&b, &d);
        d = fe_mul(&e, &e);
        let f = fe_mul(&a, &a);
        a = fe_mul(&c, &a);
        c = fe_mul(&b, &e);
        e_sub_f_and_step(&mut a, &mut b, &mut c, &mut d, &f, &x);

        fe_cswap(&mut a, &mut b, r);
        fe_cswap(&mut c, &mut d, r);
    }

    let inv_c = fe_inv(&c);
    fe_to_bytes(&fe_mul(&a, &inv_c))
}

#[inline]
fn e_sub_f_and_step(a: &mut Fe, b: &mut Fe, c: &mut Fe, d: &mut Fe, f: &Fe, x: &Fe) {
    let e = fe_add(a, c);
    *a = fe_sub(a, c);
    *b = fe_mul(a, a);
    let g = fe_sub(d, f);
    *a = fe_mul(&g, &FE_121665);
    *a = fe_add(a, d);
    *c = fe_mul(&g, a);
    *a = fe_mul(d, f);
    *d = fe_mul(b, x);
    *b = fe_mul(&e, &e);
}

/// Derives the X25519 public key corresponding to `secret` using basepoint `9`.
pub fn x25519_public(secret: [u8; 32]) -> [u8; 32] {
    let mut base = [0u8; 32];
    base[0] = 9;
    x25519(secret, base)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_fips_vector() {
        let digest = sha256(b"abc");
        assert_eq!(
            digest,
            [
                0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae,
                0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61,
                0xf2, 0x00, 0x15, 0xad,
            ]
        );
    }

    #[test]
    fn x25519_matches_rfc7748_vector() {
        let alice_priv: [u8; 32] = [
            0x77, 0x07, 0x6d, 0x0a, 0x73, 0x18, 0xa5, 0x7d, 0x3c, 0x16, 0xc1, 0x72, 0x51, 0xb2,
            0x66, 0x45, 0xdf, 0x4c, 0x2f, 0x87, 0xeb, 0xc0, 0x99, 0x2a, 0xb1, 0x77, 0xfb, 0xa5,
            0x1d, 0xb9, 0x2c, 0x2a,
        ];
        let bob_pub: [u8; 32] = [
            0xde, 0x9e, 0xdb, 0x7d, 0x7b, 0x7d, 0xc1, 0xb4, 0xd3, 0x5b, 0x61, 0xc2, 0xec, 0xe4,
            0x35, 0x37, 0x3f, 0x83, 0x43, 0xc8, 0x5b, 0x78, 0x67, 0x4d, 0xad, 0xfc, 0x7e, 0x14,
            0x6f, 0x88, 0x2b, 0x4f,
        ];
        let shared = x25519(alice_priv, bob_pub);
        assert_eq!(
            shared,
            [
                0x4a, 0x5d, 0x9d, 0x5b, 0xa4, 0xce, 0x2d, 0xe1, 0x72, 0x8e, 0x3b, 0xf4, 0x80, 0x35,
                0x0f, 0x25, 0xe0, 0x7e, 0x21, 0xc9, 0x47, 0xd1, 0x9e, 0x33, 0x76, 0xf0, 0x9b, 0x3c,
                0x1e, 0x16, 0x17, 0x42,
            ]
        );
    }

    #[test]
    fn chacha20_poly1305_round_trip_and_tamper_detection() {
        let key = [0x42u8; 32];
        let nonce = [0x07u8; 12];
        let aad = b"aetherwork-aad";
        let pt = b"secret voxel payload";
        let mut sealed = chacha20_poly1305_seal(&key, &nonce, aad, pt);
        assert_eq!(
            chacha20_poly1305_open(&key, &nonce, aad, &sealed).as_deref(),
            Some(&pt[..])
        );

        // Flip 1 bit in ciphertext -> authentication tag must reject
        sealed[0] ^= 0x01;
        assert!(chacha20_poly1305_open(&key, &nonce, aad, &sealed).is_none());

        // Multi-block payload (>192 bytes with non-64-aligned tail) exercises u64 word XOR + tail loop
        let long_pt: Vec<u8> = (0..213u8)
            .map(|i| i.wrapping_mul(37).wrapping_add(11))
            .collect();
        let mut long_sealed = chacha20_poly1305_seal(&key, &nonce, aad, &long_pt);
        assert_eq!(
            chacha20_poly1305_open(&key, &nonce, aad, &long_sealed).as_deref(),
            Some(long_pt.as_slice())
        );
        long_sealed[199] ^= 0x80;
        assert!(chacha20_poly1305_open(&key, &nonce, aad, &long_sealed).is_none());
    }

    #[test]
    fn poly1305_matches_rfc8439_section_2_5_2_vector() {
        let key: [u8; 32] = [
            0x85, 0xd6, 0xbe, 0x78, 0x57, 0x55, 0x6d, 0x33, 0x7f, 0x44, 0x52, 0xfe, 0x42, 0xd5,
            0x06, 0xa8, 0x01, 0x03, 0x80, 0x8a, 0xfb, 0x0d, 0xb2, 0xfd, 0x4a, 0xbf, 0xf6, 0xaf,
            0x41, 0x49, 0xf5, 0x1b,
        ];
        let msg = b"Cryptographic Forum Research Group";
        let mut mac = Poly1305::new(&key);
        mac.update(msg);
        assert_eq!(
            mac.finalize(),
            [
                0xa8, 0x06, 0x1d, 0xc1, 0x30, 0x51, 0x36, 0xc6, 0xc2, 0x2b, 0x8b, 0xaf, 0x0c, 0x01,
                0x27, 0xa9,
            ]
        );
    }

    #[test]
    fn chacha20_poly1305_matches_rfc8439_section_2_8_2_vector() {
        let key: [u8; 32] = [
            0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x8b, 0x8c, 0x8d,
            0x8e, 0x8f, 0x90, 0x91, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0x9b,
            0x9c, 0x9d, 0x9e, 0x9f,
        ];
        let nonce: [u8; 12] = [
            0x07, 0x00, 0x00, 0x00, 0x40, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47,
        ];
        let aad: [u8; 12] = [
            0x50, 0x51, 0x52, 0x53, 0xc0, 0xc1, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7,
        ];
        let pt = b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it.";
        let expected_tag: [u8; 16] = [
            0x1a, 0xe1, 0x0b, 0x59, 0x4f, 0x09, 0xe2, 0x6a, 0x7e, 0x90, 0x2e, 0xcb, 0xd0, 0x60,
            0x06, 0x91,
        ];
        let expected_ct_prefix: [u8; 16] = [
            0xd3, 0x1a, 0x8d, 0x34, 0x64, 0x8e, 0x60, 0xdb, 0x7b, 0x86, 0xaf, 0xbc, 0x53, 0xef,
            0x7e, 0xc2,
        ];
        let sealed = chacha20_poly1305_seal(&key, &nonce, &aad, pt);
        assert_eq!(sealed.len(), pt.len() + 16);
        assert_eq!(&sealed[..16], &expected_ct_prefix);
        assert_eq!(&sealed[pt.len()..], &expected_tag);
        assert_eq!(
            chacha20_poly1305_open(&key, &nonce, &aad, &sealed).as_deref(),
            Some(&pt[..])
        );
    }
}
