# TUGAS CODING — Aljabar Linear Komputasional (Computational Linear Algebra)
Semester 3 — D-4 Informatika (JTK POLBAN)

Dokumen ini menetapkan spesifikasi tugas praktikum dan persyaratan algoritmik untuk implementasi modul aljabar linear berbasis Python (NumPy)/C/C++. Fokus: ketepatan matematis, stabilitas numerik, dan keterulangan eksperimen.

## Capaian Pembelajaran
Mahasiswa mampu:
1) memetakan definisi aljabar linear ke prosedur komputasi yang teruji,
2) menganalisis stabilitas numerik (toleransi, kondisi hampirsingular),
3) menerapkan dekomposisi QR untuk *least squares* alih-alih normal equation,
4) mengaitkan hasil komputasi dengan aplikasi ML (regresi, embedding, similarity).

> Ketentuan umum: diperbolehkan **NumPy**; dilarang `sklearn/torch/tensorflow`. Semua fungsi disertai docstring singkat (input–output–asumsi). Gunakan `dtype=float` untuk operasi real.

---

## Berkas Wajib & Spesifikasi Algoritma

### 1) `linear_combination.py`
**Tujuan**: memeriksa apakah vektor target berada pada span kolom-kolom matriks A.  
**Algoritma**:
- Formulasi: uji keberadaan solusi untuk $A x \approx b$.
- Gunakan **least squares** via `np.linalg.lstsq(A, b, rcond=None)`.
- Keputusan: $\|A \hat{x} - b\|_2 \leq \text{tol}$ $\Rightarrow$ $b \in \text{span}(A)$.
- **Edge cases**: A kosong/kolom nol; skala nilai besar/kecil (atur `tol`).
**Fungsi minimal**:  
`is_in_span(A: np.ndarray, b: np.ndarray, tol: float = 1e-9) -> bool`

---

### 2) `independence.py`
**Tujuan**: memeriksa *linear independence* kolom-kolom matriks V.  
**Algoritma**:
- Hitung **rank(V)** menggunakan `np.linalg.matrix_rank(V, tol)`.
- Independen $\Leftrightarrow$ $\text{rank}(V) = \text{jumlah\_kolom}$.
- **Catatan**: `tol` mempengaruhi sensitivitas terhadap kebisingan numerik.
**Fungsi minimal**:  
`is_linearly_independent(V: np.ndarray, tol: float = 1e-9) -> bool`

---

### 3) `rref.py`
**Tujuan**: menghasilkan **RREF** (Reduced Row Echelon Form) dan indeks pivot.  
**Algoritma** (Gauss–Jordan numerik yang hati-hati):
1. Untuk tiap kolom, pilih pivot dengan **partial pivoting** (baris dengan nilai absolut terbesar $\geq$ `tol`).
2. Skala baris pivot agar elemen pivot = 1.
3. Nolkan elemen di atas & di bawah pivot (eliminasi ke dua arah).
4. Lanjutkan ke kolom berikutnya; simpan indeks kolom pivot.
- **Stabilitas**: hindari pembagian angka sangat kecil; lewati kolom bila `|pivot| < tol`.
**Fungsi minimal**:  
`rref(A: np.ndarray, tol: float = 1e-12) -> tuple[np.ndarray, list[int]]`

---

### 4) `basis_rank_nullity.py`
**Tujuan**: menghitung **rank**, **nullity**, dan **basis** baris/kolom.  
**Algoritma**:
- `rank(A)`: `np.linalg.matrix_rank(A, tol)`.
- `nullity(A)`: `A.shape[1] - rank(A)`.
- `row_space_basis(A)`:  
  - Dapatkan **RREF(A)**; baris tak-nol RREF adalah basis row space.  
  - Atau: basis baris A sama dengan basis kolom dari $A^T$.
- `col_space_basis(A)`:  
  - Dapatkan kolom pivot (dari RREF/A = P·R dengan pivot indices); **ambil kolom asli A** sesuai indeks tersebut.
- **Catatan**: gunakan tol konsisten dengan modul RREF.
**Fungsi minimal**:  
`rank(A)->int`, `nullity(A)->int`, `row_space_basis(A)->np.ndarray`, `col_space_basis(A)->np.ndarray`

---

### 5) `row_col_space.py`
**Tujuan**: proyeksi vektor ke **Col(A)** dan **Row(A)**.  
**Algoritma**:
- Proyeksi ke Col(A) dari $b$:  
  1) Hitung $\hat{x} = \arg\min \|A x - b\|_2$ (lstsq/QR).  
  2) Proyeksi: $p = A \hat{x}$.
- Proyeksi ke Row(A) dari $b$ ($b \in \mathbb{R}^n$):  
  - Gunakan $A^T$ karena Row(A) = Col($A^T$):  
    1) $\hat{y} = \arg\min \|A^T y - b\|_2$ $\rightarrow$ $p = A^T \hat{y}$.
- **Edge cases**: baris/kolom nol; `tol` untuk near-singular.
**Fungsi minimal**:  
`project_to_col_space(A,b)->np.ndarray`, `project_to_row_space(A,b)->np.ndarray`

---

### 6) `polynomial_basis.py`
**Tujuan**: memodelkan **$P_n$** sebagai ruang koefisien dan menguji basis kandidat.  
**Algoritma**:
- Representasi polinom $p(x) = \sum_{k=0}^n a_k x^k$ sebagai vektor $(a_0, \ldots, a_n)$.
- **Basis monomial**: $\{1, x, x^2, \ldots, x^n\}$ $\leftrightarrow$ matriks identitas (kolom vektor satuan).
- Uji basis kandidat: matriks kandidat $C \in \mathbb{R}^{(n+1) \times (n+1)}$ adalah basis $\Leftrightarrow$ **invertible** $\Leftrightarrow$ $\text{rank}(C) = n+1$.
**Fungsi minimal**:  
`monomial_basis(n)->list[np.ndarray]`, `is_basis_for_Pn(C, n, tol=1e-12)->bool`

---

### 7) `inner_product.py`
**Tujuan**: mengimplementasikan inner product, norm, dan **weighted inner product**.  
**Algoritma**:
- Inner product Euclidean: $\langle x, y \rangle = x^T y$.
- Norm 2: $\|x\|_2 = \sqrt{x^T x}$.
- Weighted inner product: $\langle x, y \rangle_W = x^T W y$ dengan **W SPD** (symmetric positive definite).  
  - **Validasi** (opsional): cek $W$ simetris ($\|W - W^T\| \leq \text{tol}$) dan SPD (mis. `np.linalg.cholesky` tidak gagal).
**Fungsi minimal**:  
`inner(x,y)->float`, `norm(x)->float`, `weighted_inner(x,y,W)->float`

---

### 8) `similarity.py`
**Tujuan**: menghitung **cosine similarity** yang stabil.  
**Algoritma**:
- $\cos(x,y) = \frac{x \cdot y}{\|x\|_2 \|y\|_2}$.
- Tambahkan `eps` kecil pada penyebut untuk mencegah pembagian nol: $\text{denom} = \max(\|x\| \cdot \|y\|, \text{eps})$.
- **Edge cases**: vektor nol $\rightarrow$ kembalikan 0.0 atau definisikan kebijakan yang konsisten di docstring.
**Fungsi minimal**:  
`cosine_similarity(x: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> float`

---

### 9) `gram_schmidt.py`
**Tujuan**: menghasilkan basis **ortonormal** dari himpunan kolom vektor.  
**Algoritma (Classical Gram–Schmidt + re-orthogonalization ringan)**:
1. Untuk kolom $v_k$, kurangi proyeksi ke basis $q_1, \ldots, q_{k-1}$:  
   $u_k = v_k - \sum \langle v_k, q_j \rangle q_j$
2. Jika $\|u_k\|_2 \leq \text{tol}$ $\rightarrow$ kolom dependen (drop).  
3. Normalisasi $q_k = u_k / \|u_k\|_2$.
- **Stabilitas**: bila dataset buruk kondisinya, tambahkan **re-orthogonalization** satu kali ($u_k \leftarrow u_k - \sum \langle u_k, q_j \rangle q_j$) atau gunakan `np.linalg.qr` dengan mode ekonomis untuk verifikasi.
**Fungsi minimal**:  
`gram_schmidt(V: np.ndarray, tol: float = 1e-12) -> np.ndarray`  (menghasilkan Q dengan kolom ortonormal)

---

### 10) `projection.py`
**Tujuan**: proyeksi ortogonal menggunakan basis ortonormal.  
**Algoritma**:
- Diberikan $Q$ dengan kolom-kolom ortonormal (hasil Gram–Schmidt/QR), proyeksi $b$ ke $\text{span}(Q)$ adalah:  
  $p = Q (Q^T b)$.
- **Verifikasi**: $b - p$ ortogonal terhadap seluruh kolom $Q$.
**Fungsi minimal**:  
`orthogonal_projection(Q: np.ndarray, b: np.ndarray) -> np.ndarray`

---

### 11) `qr_least_squares.py`
**Tujuan**: menyelesaikan $\min_x \|A x - b\|_2$ secara **stabil** dengan **QR**.  
**Algoritma (QR + back-substitution)**:
1. Dekomposisi $A = Q R$ (gunakan `np.linalg.qr(A, mode='reduced')` atau implementasi GS/Householder).  
2. Transformasi sistem: $R x = Q^T b$.
3. Selesaikan $R x$ dengan **back-substitution**.
4. Residual: $r = \|A \hat{x} - b\|_2$.
- **Catatan**: **normal equation dilarang** karena memperburuk kondisi numerik ($\text{kondisi}(A^T A) = \text{kondisi}(A)^2$).
**Fungsi minimal**:  
`qr_least_squares(A: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float]`

---