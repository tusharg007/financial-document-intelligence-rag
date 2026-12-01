"""Exercise the verified workflow through FastAPI and Streamlit with real indexes."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from api import app
from config.settings import PROJECT_ROOT


def main():
    question = "What risks does AAPL disclose about competition?"
    wrong_period = "What competition risks did AAPL disclose in 2021?"
    with patch.dict(os.environ, {"SEC_VERIFIED_ANSWERS": "1", "GROQ_API_KEY": ""}):
        client = TestClient(app)
        for query, provider, abstention in (
            (question, "extractive", False), (wrong_period, "extractive", True), (question, "groq", False),
        ):
            response = client.post("/query", json={
                "question": query, "llm_provider": provider, "use_multi_query": False, "debug": True,
            })
            response.raise_for_status()
            result = response.json()
            assert result["schema_version"] == "sec-evidence-v1"
            assert result["refusal"] is abstention
            if not abstention:
                assert result["claims"] and result["evidence"] and result["citations"]
                assert result["provider_used"] == "extractive"
            if provider == "groq":
                assert any(item["code"] == "provider_output_invalid_or_unavailable" for item in result["findings"])
            print(f"FastAPI {provider}: {result['grounding_status']}")
        ui = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30).run()
        assert not ui.exception and not ui.button[0].disabled
        ui.text_area[0].set_value(question)
        ui.checkbox[1].uncheck()
        ui.selectbox[0].select("groq")
        ui.button[0].click().run()
        assert not ui.exception and not ui.error and ui.dataframe
        print("Streamlit: missing Groq credentials fall back to cited SEC evidence")


if __name__ == "__main__":
    main()
