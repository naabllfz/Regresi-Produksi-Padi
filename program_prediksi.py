import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# =====================================================
# LOAD DATASET
# =====================================================

file_path = "dataset/Dataset Regresi Produksi Padi.xlsx"

df = pd.read_excel(file_path)

print("=" * 60)
print("DATASET REGRESI PRODUKSI PADI")
print("=" * 60)

print(f"Jumlah Data   : {len(df)}")
print(f"Periode Tahun : {df['Tahun'].min()} - {df['Tahun'].max()}")
print(f"Jumlah Bulan  : {df['Bulan'].nunique()}")

# =====================================================
# STATISTIK DESKRIPTIF
# =====================================================

print("\nSTATISTIK DESKRIPTIF")
print("-" * 60)

for kolom in [
    "Luas_Panen_Ha",
    "Luas_Sawah_Ha",
    "Produktivitas_KuHa",
    "Curah_Hujan_mm",
    "Produksi_Padi_Ton"
]:
    print(
        f"{kolom:<25} "
        f"Mean={df[kolom].mean():,.2f} "
        f"Std={df[kolom].std():,.2f}"
    )

# =====================================================
# FITUR DAN TARGET
# =====================================================

FITUR = [
    "Luas_Panen_Ha",
    "Luas_Sawah_Ha",
    "Produktivitas_KuHa",
    "Curah_Hujan_mm"
]

TARGET = "Produksi_Padi_Ton"

X = df[FITUR]
y = df[TARGET]

# =====================================================
# SPLIT DATA
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =====================================================
# SCALING UNTUK SVR
# =====================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =====================================================
# MODEL
# =====================================================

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

print("\n")
print("=" * 60)
print("PERBANDINGAN MODEL")
print("=" * 60)

print(
    f"{'Model':<20}"
    f"{'MAE':>15}"
    f"{'RMSE':>15}"
    f"{'R2':>15}"
)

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

    print(
        f"{nama:<20}"
        f"{mae:>15.2f}"
        f"{rmse:>15.2f}"
        f"{r2:>15.4f}"
    )

    if r2 > best_r2:
        best_r2 = r2
        best_model = model
        best_model_name = nama

print("\nMODEL TERBAIK")
print(f"Nama Model : {best_model_name}")
print(f"R2 Score   : {best_r2:.4f}")

# =====================================================
# TRAINING ULANG DENGAN SELURUH DATA
# =====================================================

if best_model_name == "SVR":

    X_full = scaler.fit_transform(X)

    best_model = SVR(
        kernel="rbf",
        C=100,
        gamma="scale",
        epsilon=0.1
    )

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

print("\nModel siap digunakan")

# =====================================================
# FUNGSI PREDIKSI
# =====================================================

def prediksi_produksi_padi(
        bulan,
        tahun_prediksi=[2025, 2026, 2027, 2028, 2029]
):

    data_bulan = df[df["Bulan"] == bulan]

    if len(data_bulan) == 0:
        return None

    terakhir = data_bulan.iloc[-1]

    hasil = []

    for tahun in tahun_prediksi:

        fitur_prediksi = {
            "Luas_Panen_Ha":
                terakhir["Luas_Panen_Ha"] * (1 + 0.01),

            "Luas_Sawah_Ha":
                terakhir["Luas_Sawah_Ha"] * (1 + 0.01),

            "Produktivitas_KuHa":
                terakhir["Produktivitas_KuHa"] * (1 + 0.005),

            "Curah_Hujan_mm":
                terakhir["Curah_Hujan_mm"]
        }

        X_pred = pd.DataFrame([fitur_prediksi])

        if best_model_name == "SVR":
            X_pred = scaler_full.transform(X_pred)

        prediksi = best_model.predict(X_pred)[0]

        hasil.append({
            "Tahun": tahun,
            "Prediksi_Produksi_Ton": round(prediksi, 2),
            "Luas_Panen_Ha": round(
                fitur_prediksi["Luas_Panen_Ha"], 2
            ),
            "Produktivitas_KuHa": round(
                fitur_prediksi["Produktivitas_KuHa"], 2
            )
        })

    return pd.DataFrame(hasil)

# =====================================================
# PREDIKSI SEMUA BULAN
# =====================================================

print("\n")
print("=" * 60)
print("PREDIKSI PRODUKSI PADI")
print("=" * 60)

semua_bulan = [
    "Januari",
    "Februari",
    "Maret",
    "April",
    "Mei",
    "Juni",
    "Juli",
    "Agustus",
    "September",
    "Oktober",
    "November",
    "Desember"
]

rows_output = []

for bulan in semua_bulan:

    hasil = prediksi_produksi_padi(bulan)

    if hasil is None:
        continue

    print(f"\nBULAN {bulan}")

    for _, row in hasil.iterrows():

        tahun = int(row["Tahun"])
        produksi = row["Prediksi_Produksi_Ton"]
        luas_panen = row["Luas_Panen_Ha"]
        produktivitas = row["Produktivitas_KuHa"]

        print(
            f"{tahun} | "
            f"Produksi={produksi:,.2f} Ton | "
            f"Luas Panen={luas_panen:,.0f} Ha | "
            f"Produktivitas={produktivitas:.2f}"
        )

        rows_output.append({
            "Bulan": bulan,
            "Tahun": tahun,
            "Prediksi_Produksi_Ton": produksi,
            "Luas_Panen_Ha": luas_panen,
            "Produktivitas_KuHa": produktivitas
        })

# =====================================================
# SIMPAN HASIL
# =====================================================

df_output = pd.DataFrame(rows_output)

output_file = "hasil_prediksi_produksi_padi.xlsx"

df_output.to_excel(
    output_file,
    index=False
)

print("\n")
print("=" * 60)
print("HASIL DISIMPAN")
print("=" * 60)

print(f"File : {output_file}")
print(f"Jumlah Prediksi : {len(df_output)}")

# =====================================================
# FEATURE IMPORTANCE
# =====================================================

if best_model_name == "Random Forest":

    print("\n")
    print("=" * 60)
    print("FEATURE IMPORTANCE")
    print("=" * 60)

    importance = sorted(
        zip(FITUR, best_model.feature_importances_),
        key=lambda x: x[1],
        reverse=True
    )

    for fitur, nilai in importance:

        print(
            f"{fitur:<25}"
            f"{nilai*100:.2f}%"
        )

# =====================================================
# TOTAL PRODUKSI PER TAHUN
# =====================================================

print("\n")
print("=" * 60)
print("TOTAL PRODUKSI PER TAHUN")
print("=" * 60)

total_tahun = (
    df_output
    .groupby("Tahun")["Prediksi_Produksi_Ton"]
    .sum()
    .reset_index()
)

for _, row in total_tahun.iterrows():

    print(
        f"{int(row['Tahun'])} : "
        f"{row['Prediksi_Produksi_Ton']:,.2f} Ton"
    )

print("\nSELESAI")
