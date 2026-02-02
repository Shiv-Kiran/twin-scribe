import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.getcwd(), '.')))

from backend.utils.iam_parser import IAMOfflineParser

try:
    parser = IAMOfflineParser(data_root="data")
    form_id = "a01-000u"
    print(f"Testing parse_form for {form_id}...")
    form_data = parser.parse_form(form_id)
    print(f"Success! Found {len(form_data)} words in form.")
    for i, word in enumerate(form_data[:3]):
        print(f"Word {i}: '{word['text']}' at ({word['x']}, {word['y']}) with {len(word['strokes'])} strokes.")
except Exception as e:
    print(f"Error during parsing test: {e}")
    import traceback
    traceback.print_exc()
