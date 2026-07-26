import pandas as pd
import os
from sklearn.preprocessing import StandardScaler

def run_preprocessing(input_path, output_dir):
    print(f"[*] Memulai Data Loading dari: {input_path}")
    df = pd.read_csv(input_path)
    
    print("[*] Melakukan Data Preprocessing (Scaling)...")
    # Pisahkan fitur dan target
    X = df.drop('status_kredit', axis=1)
    y = df['status_kredit']
    
    # Lakukan scaling
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
    
    # Gabungkan kembali
    df_processed = pd.concat([X_scaled, y], axis=1)
    
    # Simpan hasil preprocessing
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "credit_scoring_processed.csv")
    df_processed.to_csv(output_path, index=False)
    
    print(f"[+] Otomatisasi Selesai! Data siap dilatih tersimpan di: {output_path}")
    return output_path

if __name__ == "__main__":
    # 1. Dapatkan path dari folder tempat script ini berada (folder 'preprocessing')
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    
    # 2. Susun path input: naik satu level (..), lalu masuk ke 'credit_scoring_raw'
    INPUT_DATA = os.path.join(BASE_DIR, "..", "credit_scoring_raw", "credit_scoring.csv")
    
    # 3. Susun path output: tetap di dalam folder 'preprocessing'
    OUTPUT_FOLDER = os.path.join(BASE_DIR, "credit_scoring_preprocessing")
    
    # Eksekusi fungsi
    run_preprocessing(INPUT_DATA, OUTPUT_FOLDER)