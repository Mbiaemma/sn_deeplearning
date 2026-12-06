# API FastAPI — Vegetable CNN & CVX LSTM

Backend FastAPI destiné à Render et interface Streamlit destinée à Streamlit Community Cloud.

## 1. Modèles attendus

Placer les deux artefacts issus des notebooks dans `models/` :

- `models/vegetable_images_classificator.pth`
- `models/lstm_cvx_model.pth`

Le dépôt ne contient volontairement pas les poids : ils doivent être exportés depuis tes notebooks et ajoutés au projet.

### CNN légumes

Le notebook choisit `final_model = model_mobilenet`, puis sauvegarde directement `final_model.state_dict()`. L'API reconstruit donc `torchvision.models.mobilenet_v3_large` avec une dernière couche de 4 classes.

L'ordre des classes doit correspondre exactement à `image_datasets['train'].classes`. Le notebook indique :
`Potato`, `Pumpkin`, `Radish`, `Tomato`.

Prétraitement d'inférence repris du notebook : Resize(256), CenterCrop(224), ToTensor et normalisation ImageNet.

### LSTM CVX

Le notebook sauvegarde un dictionnaire contenant :
- `model_state_dict`
- `mu`
- `sigma`
- `seq_length`

L'architecture est LSTM(input_dim=1, hidden_dim=32, num_layers=1) puis Linear(32, 1).

## 2. Exporter les modèles depuis les notebooks

Dans le notebook légumes, après l'entraînement et la sélection de MobileNetV3 :

```python
import os
os.makedirs("models", exist_ok=True)
torch.save(final_model.state_dict(), "models/vegetable_images_classificator.pth")
```

Dans le notebook CVX, après l'entraînement et la restauration de `best_state` :

```python
import os
os.makedirs("models", exist_ok=True)
torch.save({
    "model_state_dict": model.state_dict(),
    "mu": float(mu),
    "sigma": float(sigma),
    "seq_length": int(seq_length),
}, "models/lstm_cvx_model.pth")
```

Télécharger ces deux fichiers depuis Colab/Drive, puis les déposer dans le dossier `models/` du projet. Vérifier que `sigma` est bien celui calculé uniquement sur l'ensemble d'entraînement.

## 3. Lancer localement

Python 3.11 recommandé.

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
uvicorn app.main:app --reload
```

Documentation interactive : http://127.0.0.1:8000/docs

## 4. Routes disponibles

| Méthode | Route | Rôle |
|---|---|---|
| GET | `/` | Présentation de l'API |
| GET | `/health` | État des deux modèles |
| GET | `/vegetables/classes` | Classes reconnues |
| POST | `/vegetables/predict` | Une image (`file`) |
| POST | `/vegetables/predict/batch` | Plusieurs images (`files`) |
| POST | `/cvx/forecast` | Prévision CVX (`horizon`: 5 ou 21) |

Exemple CVX :

```bash
curl -X POST http://127.0.0.1:8000/cvx/forecast \
  -H "Content-Type: application/json" \
  -d '{"horizon": 5}'
```

Pour tester une image :

```bash
curl -X POST http://127.0.0.1:8000/vegetables/predict \
  -F "file=@tomato.jpg"
```

## 5. Déploiement Render

1. Créer un dépôt GitHub et y pousser le projet avec les deux fichiers dans `models/`.
2. Dans Render, créer un **Web Service** relié au dépôt.
3. Render détecte `render.yaml`. Sinon :
   - Build command : `pip install -r requirements.txt`
   - Start command : `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
4. Vérifier `https://TON-SERVICE.onrender.com/health` et `/docs`.

Attention : les poids PyTorch peuvent rendre le dépôt volumineux. Pour un projet plus durable, stocker les artefacts dans un stockage persistant ou objet et les récupérer au démarrage. Le disque local d'un service Render peut être éphémère selon le type de service et sa configuration. Vérifier aussi la mémoire et le plan Render compatibles avec PyTorch.

## 6. Déploiement Streamlit Community Cloud

1. Garder `streamlit_app.py` dans le dépôt GitHub.
2. Créer une nouvelle application Streamlit en sélectionnant ce dépôt et `streamlit_app.py`.
3. Dans les paramètres Secrets de Streamlit, ajouter :

```toml
API_URL = "https://TON-SERVICE.onrender.com"
```

4. L'application appelle l'API Render, elle ne charge pas les modèles localement.

Créer un `requirements.txt` spécifique à Streamlit si tu sépares l'interface dans un autre dépôt :

```text
streamlit
requests
pandas
```

## 7. Points importants sur la prévision CVX

Le notebook entraîne le LSTM pour prévoir le rendement logarithmique normalisé de la prochaine séance, avec une fenêtre de 5 rendements. L'API réutilise récursivement les rendements prédits pour générer 5 ou 21 valeurs.

Les dates sont des jours ouvrés lundi-vendredi, pas un calendrier officiel des séances NYSE. Les jours fériés boursiers ne sont donc pas exclus. La prévision récursive peut amplifier les erreurs et ne constitue pas un conseil financier.

## 8. Limites à vérifier avant la mise en production

- Vérifier que le checkpoint CNN correspond bien à MobileNetV3 Large et à l'ordre des classes.
- Tester les prédictions sur quelques images du jeu de test.
- Vérifier le checkpoint LSTM et comparer une prévision à un pas avec le résultat du notebook.
- Yahoo Finance est une source externe non contractuelle : ses données peuvent être indisponibles ou modifiées.
- Ajouter authentification, limites de débit et validation CORS explicite si l'API devient publique.
- Les services gratuits peuvent s'endormir et redémarrer ; prévoir un temps d'attente côté Streamlit.
