.PHONY: install data db train train-bert api dashboard test up docker-train
install:        ; pip install -r requirements.txt
data:           ; python -m src.data.generate_synthetic
db:             ; python -m src.db.database
train:          ; python -m src.models.train_fraud && python -m src.models.train_credit && python -m src.models.train_complaints --model tfidf
train-bert:     ; pip install -r requirements-nlp.txt && python -m src.models.train_fraud --sbert && python -m src.models.train_credit --sbert && python -m src.models.train_complaints --model bert
api:            ; uvicorn src.api.main:app --reload --port 8000
dashboard:      ; streamlit run src/dashboard/app.py
test:           ; pytest -q
docker-train:   ; docker compose --profile train run --rm trainer
up:             ; docker compose up --build
