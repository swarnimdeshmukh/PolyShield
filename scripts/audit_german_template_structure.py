import os
import re
import requests
from bs4 import BeautifulSoup, Tag

API_URL = "https://de.wikipedia.org/w/api.php"
REVISION_ID = 271712461

HEADERS = {
    "User-Agent": (
        "PolyShieldResearch/1.0 "
        f"({os.getenv('POLYSHIELD_CONTACT', 'research@example.com')})"
    )
}


def clean_text(node):
    return re.sub(r"\s+", " ", node.get_text(" ", strip=True)).strip()


def main():
    response = requests.get(
        API_URL,
        params={
            "action": "parse",
            "oldid": REVISION_ID,
            "prop": "text",
            "format": "json",
        },
        headers=HEADERS,
        timeout=45,
    )
    response.raise_for_status()

    html = response.json()["parse"]["text"]["*"]
    soup = BeautifulSoup(html, "html.parser")

    root = soup.select_one(".mw-parser-output")
    if root is None:
        raise RuntimeError("Could not find .mw-parser-output")

    targets = []

    for node in root.find_all(["div", "table", "span"]):
        text = clean_text(node)

        if (
            "grundsätzlichen Überarbeitung" in text
            or "entferne anschließend diese Markierung" in text
        ):
            if len(text) < 1500:
                targets.append(node)

    print("=" * 90)
    print("GERMAN MAINTENANCE TEMPLATE STRUCTURE")
    print("=" * 90)
    print(f"Matching elements: {len(targets)}")

    for index, target in enumerate(targets, 1):
        print("\n" + "=" * 90)
        print(f"TARGET {index}")
        print("=" * 90)

        current = target

        for depth in range(5):
            if not isinstance(current, Tag):
                break

            print(f"\nANCESTOR LEVEL {depth}")
            print("Tag:", current.name)
            print("ID:", current.get("id"))
            print("Classes:", current.get("class"))
            print("Data attributes:", {
                key: value
                for key, value in current.attrs.items()
                if key.startswith("data-")
            })
            print("Text:", clean_text(current)[:1000])

            current = current.parent

        print("\nRAW TARGET HTML:")
        print(target.prettify()[:5000])

    print("\nAUDIT COMPLETE — no files modified.")


if __name__ == "__main__":
    main()