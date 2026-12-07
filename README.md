# Ruang Pas AI

Web rekomendasi outfit dengan kamera live, virtual try-on, dan chat stylist AI (Streamlit).

## Fitur
- Kamera live: pose tubuh dideteksi (MediaPipe), warna baju yang sedang dipakai dibaca, rekomendasi muncul langsung di samping kamera.
- Virtual try-on: klik "Coba pakai" dan pakaian menempel di badan secara live (atasan, bawahan, outer).
- Chat stylist: jawab berdasarkan tinggi, berat, acara, dan warna baju di kamera. AI langsung memasang outfit pilihannya di kamera.
- Tab Foto sebagai cadangan jika kamera live terblokir jaringan.

## Deploy (GitHub + Streamlit Community Cloud)
1. Upload semua isi folder ini ke repo GitHub (`outfit-ai`), termasuk `packages.txt` dan `.streamlit/`.
2. Di share.streamlit.io pilih repo, branch, file utama `app.py`. Di Advanced settings pilih Python 3.11.
3. Opsional untuk chat AI penuh: Settings > Secrets, isi
   `ANTHROPIC_API_KEY = "sk-ant-..."`. Tanpa key, aplikasi memakai rekomendasi berbasis aturan.

## Memakai foto pakaian asli
Simpan foto pakaian di `assets/clothes/` dengan nama persis seperti kolom `file` di `catalog.csv`
(contoh `assets/clothes/jeans_biru.png`).
- Format PNG dengan latar transparan paling bagus (hapus latar di remove.bg atau Canva).
- Foto JPG/PNG berlatar putih juga jalan: latar putih dibuang otomatis.
- Foto produk tampak depan, pakaian rata dan simetris, hasil paling rapi.
- Pakai foto milik sendiri atau berlisensi. Jangan ambil gambar toko tanpa izin.
- Item tanpa foto tampil sebagai siluet berwarna.

## Tambah item
Tambah baris di `catalog.csv`: id, nama, kategori (atasan/bawahan/outer), warna, hex, gaya, acara, potongan (slim/regular/loose), untuk (pria/wanita/unisex), file.
Nama warna harus salah satu: hitam, putih, abu, merah, biru, hijau, kuning, coklat, krem, ungu, pink, oranye.

## Catatan
- Berdiri 1,5 sampai 2 meter dari kamera, bahu sampai pinggul terlihat, cahaya cukup.
- Try-on ini tempelan 2D, bukan simulasi kain 3D. Hasilnya paling pas untuk posisi menghadap depan.
- Video diproses di server Streamlit dan tidak disimpan oleh aplikasi.
