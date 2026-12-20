# Langkah update repo SA_AGFS ke release v2.1.0 (syarat editor no. 1)

File di zip ini sudah diperbarui: README (BDHS 2017-18, 30 pertanyaan), datasets_config.py
(daftar kandidat 30/19/24), notebook, docs/candidate_variables.md, results/README.md (tanpa "pending"),
CHANGELOG 2.1.0, plots.py (DHS lama dihapus dari Tabel 4/Gambar 2), reporting.py (Tabel 8 juga 4 desimal),
dan check_release.py.

1. Timpa isi folder repo lokal dengan isi zip ini.
2. PENTING: bandingkan datasets_config.py ini dengan konfigurasi yang benar-benar dipakai untuk run
   rev_outputs2 di laptop. Daftar `features` sudah diisi; `categorical` dan `special_missing` harus
   disalin dari konfigurasi run tersebut (atau timpa seluruh file dengan file run, asal nama survei
   BDHS 2017-18 dan jumlah 30/19/24 tetap). Nama variabel turunan MICS (DDS, MDD, NutritionSupport)
   samakan dengan nama kolom di file harmonised.
3. Salin semua keluaran non-identitas dari rev_outputs2 ke SA-AGFS/results/ (table*.csv, tableS*.csv,
   results_per_fold.csv, sensitivity_per_fold.csv, selected_variables_per_fold.json, summary_all.csv,
   paper_numbers.json, k_agreement.csv, size_grids.csv, ssgi_rule_reference*.csv, fig*.png, dan
   folds\folds_<survey>.csv hasil export_folds.bat -> simpan sebagai fold_assignments_<survey>.csv).
   JANGAN menyalin data mentah atau file probabilitas per-record.
4. Dari folder SA-AGFS:  python run.py tables --out results   (membuat Tabel 8 dengan AP 4 desimal)
5. python check_release.py   -> harus "OK: ready to tag v2.1.0".
6. git add -A ; git commit -m "Release 2.1.0: BDHS 2017-18 configuration and results of the revised paper"
   git tag v2.1.0 ; git push ; git push origin v2.1.0
   (Opsional: buat GitHub Release dari tag v2.1.0.)
