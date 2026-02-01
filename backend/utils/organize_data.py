import os
import shutil

DATA_DIR = "data"
IMAGES_DIR = os.path.join(DATA_DIR, "images")
XML_DIR = os.path.join(DATA_DIR, "xml")

os.makedirs(IMAGES_DIR, exist_ok=True)
os.makedirs(XML_DIR, exist_ok=True)

# Items to ignore/protect
PROTECTED = ["images", "xml", "lineStrokes", "original-xml-part", "words", "ascii"]

def organize():
    print("Organizing data folder...")
    items = os.listdir(DATA_DIR)
    
    moved_count = 0
    for item in items:
        src = os.path.join(DATA_DIR, item)
        
        # specific check for our .tgz files
        if item.endswith(".tgz") or item.endswith(".tar.gz"):
            continue
            
        if item in PROTECTED:
            continue
            
        # If it's a folder like 'a01', 'b02', etc. move to images
        # The structure of IAM is usually letter-based folders
        if os.path.isdir(src):
            dst = os.path.join(IMAGES_DIR, item)
            print(f"Moving {item} -> {IMAGES_DIR}")
            shutil.move(src, dst)
            moved_count += 1
            
    print(f"Cleanup complete. Moved {moved_count} folders to {IMAGES_DIR}.")

if __name__ == "__main__":
    organize()
