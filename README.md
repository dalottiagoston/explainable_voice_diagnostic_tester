# Explainable Voice Diagnostic Tester

Ez a projekt egy többkomponensű, magyarázható gépi tanulási pipeline
beszéddiagnosztikai feladatokhoz.\
A rendszer audiofájlokból **osztályozást** (healthy vs patient) vagy
**regressziót** végez, többféle hangreprezentáció és modell párhuzamos
kiértékelésével, SHAP/LIME alapú magyarázhatósággal.

## Funkciók

### 1. Feature extraction branchek

-   **eGeMAPS** (openSMILE)
-   **x-vector** (SpeechBrain)
-   **ECAPA-TDNN**
-   **ResNet speaker embedding**
-   **WavLM-large** (HuggingFace)
-   **End-to-end CNN** (mel-spektrogram alapú)

### 2. Előfeldolgozás

-   median imputálás\
-   z-score normalizálás\
-   opcionális PCA\
-   DNN feature-eknél korreláció alapú **top-k kiválasztás**

### 3. Modellezés (Nested CV)

-   SVM, Logistic Regression\
-   Random Forest, XGBoost\
-   MLP\
-   Regresszorok: SVR, Ridge, RF, XGB\
-   GMM (külön kezelés)

### 4. Explainable AI

-   **SHAP**: beeswarm, bar plot, top-k feature lista\
-   **LIME**: lokális magyarázatok\
-   **Probe analysis**: információnövekmény a DNN embeddingek és az
    eGeMAPS között

## Bemenet

    data/
        patient_audio/
        healthy_audio/
        regression_targets.csv

## Futtatás

    pip install -r requirements.txt
    python main.py

## Kimenetek

    outputs/
        features/
        preds/
        evals/
        shap/
        lime/
        probe/
        e2e_cnn/
        logs/

## Cél

Patológiás beszéd vizsgálata, reprezentációk összehasonlítása, modellek
magyarázhatósága.

## Licence

A projekt szabadon használható és bővíthető.
