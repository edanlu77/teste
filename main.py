from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, Literal, Dict, Tuple
import os
from dotenv import load_dotenv

# ======================
# Config & Inicialização
# ======================
load_dotenv()

GROQ_API_KEY = (os.getenv("GROQ_API_KEY") or "").strip()
FORCE_IA = (os.getenv("FORCE_IA") or "").strip().lower() in {"1", "true", "yes", "on"}

print("GROQ_API_KEY prefix:", repr(GROQ_API_KEY[:7]) if GROQ_API_KEY else "NENHUMA")
print("FORCE_IA:", FORCE_IA)

client = None
groq_enabled = False
if GROQ_API_KEY:
    try:
        from groq import Groq
        client = Groq(api_key=GROQ_API_KEY)
        groq_enabled = True
        print("Groq habilitado ✅")
    except Exception as e:
        print("Falha ao iniciar Groq, usando fallback. Motivo:", repr(e))

app = FastAPI(title="BOT Clínicas", version="0.4.0")

# CORS liberado (ajuste origens se publicar)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # em produção, restrinja
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ================
# Modelos de dados
# ================
class WebhookMessage(BaseModel):
    sender: str = Field(..., description="Identificador do paciente (telefone/ID)")
    text: str = Field(..., description="Mensagem do paciente")
    city: Optional[str] = Field(None, description="Cidade/unidade (opcional)")
    channel: Optional[Literal["whatsapp", "web", "sms"]] = "whatsapp"

# ======================
# Tabela e heurísticas
# ======================
PRECO: Dict[Tuple[str, str], float] = {
    ("cardiologia", "sao paulo"): 280.0,
    ("dermatologia", "sao paulo"): 220.0,
    ("ortopedia", "sao paulo"): 250.0,
    # adicione mais combos aqui:
    # ("cardiologia", "rio de janeiro"): 300.0,
}
DEFAULT_CITY = "sao paulo"

def normalize_city(c: Optional[str]) -> str:
    if not c:
        return DEFAULT_CITY
    return c.strip().lower()

def detectar_especialidade(txt: str) -> Optional[str]:
    t = (txt or "").lower()
    # melhora palavras-chave
    if any(k in t for k in ("cardio", "cardiolog")):
        return "cardiologia"
    if any(k in t for k in ("dermato", "pele", "mancha", "alergia")):
        return "dermatologia"
    if any(k in t for k in ("ortop", "coluna", "joelho", "tornozelo", "ombro", "fratura", "queda")):
        return "ortopedia"
    return None

def preco_especialidade(esp: str, city: Optional[str]) -> Optional[float]:
    return PRECO.get((esp, normalize_city(city)))

# ==============
# Groq Helpers
# ==============
def call_groq(system_prompt: str, user_text: str) -> str:
    """
    Chama a IA da Groq e retorna o 'content' (string).
    Lança exceção se houver erro (tratamos na rota).
    """
    if not client:
        raise RuntimeError("client_groq_inexistente")

    completion = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ],
        temperature=0.3,
    )

    # robusto para diferentes formatos do SDK
    msg = completion.choices[0].message
    content = getattr(msg, "content", None)
    if content is None and isinstance(msg, dict):
        content = msg.get("content")
    if content is None:
        content = str(msg)

    return (content or "").strip()

SYSTEM_PROMPT = (
    "Você é um atendente simpático de uma clínica. "
    "Ajude o paciente a marcar consulta. Peça somente o essencial: especialidade, cidade/unidade "
    "e janela (manhã/tarde). Se souber o preço, informe. Responda de forma breve, cordial e clara."
)

# =========
# Endpoints
# =========
@app.get("/")
def home():
    return {"msg": "BOT Clínicas está rodando 🚀"}

@app.get("/health")
def health():
    return {"status": "ok", "groq": groq_enabled, "force_ia": FORCE_IA}

@app.get("/groq-test")
def groq_test():
    if not groq_enabled:
        return {"ok": False, "motivo": "GROQ_API_KEY ausente ou client não iniciou"}
    try:
        content = call_groq("Responda com uma frase curta.", "Diga 'ok IA'.")
        return {"ok": True, "content": content}
    except Exception as e:
        return {"ok": False, "erro": repr(e)}

@app.post("/webhook")
def webhook(payload: WebhookMessage):
    """
    Fluxo:
      1) Tenta IA Groq (se disponível ou se FORCE_IA for True).
      2) Se falhar (ou se IA ausente e FORCE_IA for False), usa regras simples.
    """
    user_text = (payload.text or "").strip()

    # IA obrigatória?
    if FORCE_IA:
        if not groq_enabled:
            raise HTTPException(status_code=503, detail="IA indisponível no momento.")
        try:
            ia_reply = call_groq(SYSTEM_PROMPT, user_text)
            return {
                "paciente": payload.sender,
                "mensagem": user_text,
                "resposta_bot": ia_reply,
                "usou_ia": True,
            }
        except Exception as e:
            # Se IA for obrigatória, não cai em fallback: retorna erro 503
            print("Groq falhou (FORCE_IA=True):", repr(e))
            raise HTTPException(status_code=503, detail=f"IA indisponível: {e}")

    # IA opcional (tenta, se falhar cai no fallback)
    if groq_enabled:
        try:
            ia_reply = call_groq(SYSTEM_PROMPT, user_text)
            return {
                "paciente": payload.sender,
                "mensagem": user_text,
                "resposta_bot": ia_reply,
                "usou_ia": True,
            }
        except Exception as e:
            print("Groq falhou, usando fallback. Motivo:", repr(e))

    # Fallback por regras (sem IA)
    esp = detectar_especialidade(user_text)
    if not esp:
        return {
            "paciente": payload.sender,
            "mensagem": user_text,
            "resposta_bot": (
                "Para te ajudar melhor, me diga a especialidade (cardiologia, dermatologia, ortopedia) "
                "e a cidade/unidade. 😉"
            ),
            "usou_ia": False,
        }

    valor = preco_especialidade(esp, payload.city)
    if valor is not None:
        resposta = (
            f"Perfeito! {esp.title()} a partir de R$ {valor:.2f}. "
            "Você prefere na parte da manhã ou da tarde?"
        )
    else:
        resposta = (
            f"Entendi {esp}. Qual cidade/unidade você prefere? "
            "Assim te passo o preço certinho. Prefere manhã ou tarde?"
        )

    return {
        "paciente": payload.sender,
        "mensagem": user_text,
        "resposta_bot": resposta,
        "usou_ia": False,
    }
