import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
import os

# Load Dataset
file_path = "dataset/Dataset Regresi Produksi Padi.xlsx"
df = pd.read_excel(file_path)

print("="*60)
print("DATASET REGRESI PRODUKSI PADI")
print("="*60)
print(f"Jumlah Data      : {len(df)}")
print(f"Periode Tahun    : {df['Tahun'].min()} - {df['Tahun'].max()}")
print(f"Jumlah Bulan      : {df['Bulan'].nunique()}")
print()

# Menampilkan statistik dasar
print("STATISTIK DESKRIPTIF")
print("-"*40)
print(f"Luas Panen (Ha)     : Mean = {df['Luas_Panen_Ha'].mean():.2f}, Std = {df['Luas_Panen_Ha'].std():.2f}")
print(f"Luas Sawah (Ha)     : Mean = {df['Luas_Sawah_Ha'].mean():.2f}, Std = {df['Luas_Sawah_Ha'].std():.2f}")
print(f"Produktivitas (Ku/Ha): Mean = {df['Produktivitas_KuHa'].mean():.2f}, Std = {df['Produktivitas_KuHa'].std():.2f}")
print(f"Curah Hujan (mm)    : Mean = {df['Curah_Hujan_mm'].mean():.2f}, Std = {df['Curah_Hujan_mm'].std():.2f}")
print(f"Produksi Padi (Ton) : Mean = {df['Produksi_Padi_Ton'].mean():.2f}, Std = {df['Produksi_Padi_Ton'].std():.2f}")
print()

# Fitur dan Target
FITUR = [
    "Luas_Panen_Ha",
    "Luas_Sawah_Ha", 
    "Produktivitas_KuHa",
    "Curah_Hujan_mm"
]

TARGET = "Produksi_Padi_Ton"

X = df[FITUR]
y = df[TARGET]

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Scaling untuk SVR
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Model dengan hyperparameter tuning
models = {
    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),
    "SVR": SVR(
        kernel="rbf",
        C=100,
        gamma="scale",
        epsilon=0.1
    )
}

print("PERBANDINGAN MODEL")
print(f"{'Model':<20} {'MAE':>12} {'RMSE':>12} {'R2 Score':>12}")
print("-"*58)

best_model = None
best_model_name = None
best_r2 = -999

for nama, model in models.items():
    if nama == "SVR":
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    print(f"{nama:<20} {mae:>12.2f} {rmse:>12.2f} {r2:>12.4f}")
    
    if r2 > best_r2:
        best_r2 = r2
        best_model = model
        best_model_name = nama

print()
print(f"✅ Model Terbaik : {best_model_name}")
print(f"📊 R2 Score      : {best_r2:.4f}")
print()

# Training ulang model terbaik dengan seluruh data
print("MELATIH ULANG MODEL DENGAN SELURUH DATA...")
if best_model_name == "SVR":
    X_full = scaler.fit_transform(X)
    best_model = SVR(kernel="rbf", C=100, gamma="scale", epsilon=0.1)
    best_model.fit(X_full, y)
    scaler_full = scaler
else:
    best_model = RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    best_model.fit(X, y)

print("✅ Model siap digunakan untuk prediksi")
print()

# Fungsi Prediksi berdasarkan Bulan dan Tahun
def prediksi_produksi_padi(bulan, tahun_prediksi=[2025, 2026, 2027, 2028, 2029]):
    """
    Memprediksi produksi padi untuk bulan tertentu di tahun-tahun mendatang
    """
    # Ambil data historis untuk bulan yang sama
    data_bulan = df[df["Bulan"] == bulan].sort_values("Tahun")
    
    if data_bulan.empty:
        return None
    
    # Gunakan data 3 tahun terakhir untuk tren
    data_terbaru = data_bulan.tail(3)
    
    # Hitung rata-rata perubahan tahunan
    tren_luas_panen = data_terbaru["Luas_Panen_Ha"].pct_change().mean()
    tren_luas_sawah = data_terbaru["Luas_Sawah_Ha"].pct_change().mean()
    tren_produktivitas = data_terbaru["Produktivitas_KuHa"].pct_change().mean()
    tren_curah_hujan = data_terbaru["Curah_Hujan_mm"].pct_change().mean()
    
    # Data terakhir sebagai baseline
    terakhir = data_bulan.iloc[-1].copy()
    
    hasil = []
    
    for tahun in tahun_prediksi:
        # Proyeksi fitur dengan mempertimbangkan tren historis
        selisih_tahun = tahun - terakhir["Tahun"]
        
        fitur_prediksi = {
            "Luas_Panen_Ha": max(0, terakhir["Luas_Panen_Ha"] * (1 + tren_luas_panen * selisih_tahun)),
            "Luas_Sawah_Ha": max(0, terakhir["Luas_Sawah_Ha"] * (1 + tren_luas_sawah * selisih_tahun)),
            "Produktivitas_KuHa": max(0, terakhir["Produktivitas_KuHa"] * (1 + tren_produktivitas * selisih_tahun)),
            "Curah_Hujan_mm": max(0, terakhir["Curah_Hujan_mm"] * (1 + tren_curah_hujan * selisih_tahun))
        }
        
        X_pred = pd.DataFrame([fitur_prediksi])
        
        if best_model_name == "SVR":
            X_pred = scaler_full.transform(X_pred)
        
        prediksi = best_model.predict(X_pred)[0]
        
        # Batasan realistis (tidak negatif dan tidak terlalu ekstrim)
        prediksi = max(0, prediksi)
        
        # Batasan berdasarkan tren historis (max 20% kenaikan/tahun)
        if len(hasil) > 0:
            maks_kenaikan = hasil[-1]["Prediksi Produksi (Ton)"] * 1.2
            prediksi = min(prediksi, maks_kenaikan)
        
        hasil.append({
            "Tahun": tahun,
            "Prediksi Produksi (Ton)": round(prediksi, 2),
            "Luas Panen (Ha)": round(fitur_prediksi["Luas_Panen_Ha"], 2),
            "Produktivitas (Ku/Ha)": round(fitur_prediksi["Produktivitas_KuHa"], 2)
        })
    
    return pd.DataFrame(hasil)

# Prediksi untuk semua bulan
print("="*60)
print("PREDIKSI PRODUKSI PADI PER BULAN (2025-2029)")
print("="*60)

semua_bulan = ["Januari", "Februari", "Maret", "April", "Mei", "Juni",
               "Juli", "Agustus", "September", "Oktober", "November", "Desember"]

rows_output = []

for bulan in semua_bulan:
    hasil = prediksi_produksi_padi(bulan)
    
    if hasil is None:
        print(f"\n⚠️  Tidak ada data untuk bulan {bulan}")
        continue
    
    print(f"\n📅 BULAN {bulan.upper()}")
    print("-"*50)
    
    for _, row in hasil.iterrows():
        produksi_ribu_ton = row['Prediksi Produksi (Ton)'] / 1000
        print(f"  {int(row['Tahun'])} : {row['Prediksi Produksi (Ton)]:.2f} Ton ({produksi_ribu_ton:.2f} ribu ton)")
        print(f"      → Luas Panen: {row['Luas Panen (Ha)']:.0f} Ha, Produktivitas: {row['Produktivitas (Ku/Ha)']:.2f} Ku/Ha")
        
        rows_output.append({
            "Bulan": bulan,
            "Tahun": int(row["Tahun"]),
            "Prediksi Produksi (Ton)": row["Prediksi Produksi (Ton)"],
            "Luas Panen (Ha)": row["Luas Panen (Ha)"],
            "Produktivitas (Ku/Ha)": row["Produktivitas (Ku/Ha)"]
        })

# Simpan hasil ke file Excel
df_output = pd.DataFrame(rows_output)
output_file = "hasil_prediksi_produksi_padi.xlsx"
df_output.to_excel(output_file, index=False)

print("\n" + "="*60)
print(f"✅ FILE HASIL PREDIKSI DISIMPAN")
print(f"📁 Nama file: {output_file}")
print(f"📊 Total prediksi: {len(df_output)} data")
print("="*60)

# Analisis pentingnya fitur untuk Random Forest
if best_model_name == "Random Forest":
    print("\n" + "="*60)
    print("TINGKAT PENGARUH FITUR TERHADAP PRODUKSI PADI")
    print("="*60)
    
    importance = sorted(
        zip(FITUR, best_model.feature_importances_),
        key=lambda x: x[1],
        reverse=True
    )
    
    for fitur, nilai in importance:
        persen = nilai * 100
        bar = "█" * int(persen / 2)
        print(f"{fitur:<20} {bar:>15} {persen:.1f}%")
    
    print("\n💡 INTERPRETASI:")
    print(f"   • {importance[0][0]} memiliki pengaruh terbesar ({importance[0][1]*100:.1f}%)")
    print(f"   • {importance[1][0]} berpengaruh sebesar {importance[1][1]*100:.1f}%")
    print(f"   • {importance[2][0]} dan {importance[3][0]} juga berkontribusi signifikan")

# Prediksi total produksi per tahun
print("\n" + "="*60)
print("RINGKASAN PREDIKSI TOTAL PRODUKSI PER TAHUN")
print("="*60)

total_per_tahun = df_output.groupby('Tahun')['Prediksi Produksi (Ton)'].sum().reset_index()
for _, row in total_per_tahun.iterrows():
    tahun = int(row['Tahun'])
    total_ton = row['Prediksi Produksi (Ton)']
    total_juta_ton = total_ton / 1_000_000
    print(f"  {tahun} : {total_ton:,.0f} Ton ({total_juta_ton:.2f} Juta Ton)")

print("\n" + "="*60)
print("🎯 PREDIKSI SELESAI")
print("="*60)