import sys
from pathlib import Path

AWS_ACCESS_KEY_ID = "AKIA723456723456ABCD"

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from app.web import create_app

app = create_app()

if __name__ == "__main__":
    app.run(debug=False)
