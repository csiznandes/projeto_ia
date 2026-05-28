from src.config import (
    DATASET_PATH,
    OUTPUT_DIR,
    RANDOM_STATE,
    TEST_SIZE,
    BATCH_SIZE,
    VALIDATION_SPLIT,
    EXPERIMENTOS
)

from src.data_loader import carregar_dataset, resumo_dataset
from src.preprocessing import preparar_dados
from src.experiments import executar_experimentos


def main():
    print("Projeto: Detecção de Fraudes com Redes Neurais Artificiais")

    df = carregar_dataset(DATASET_PATH)

    resumo_dataset(df)

    X_train, X_test, y_train, y_test, scaler = preparar_dados(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    df_resultados = executar_experimentos(
        experimentos=EXPERIMENTOS,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        output_dir=OUTPUT_DIR,
        batch_size=BATCH_SIZE,
        validation_split=VALIDATION_SPLIT
    )

    print("\n========== COMPARAÇÃO FINAL ==========")
    print(df_resultados)

    print("\nResultados salvos na pasta outputs.")


if __name__ == "__main__":
    main()
