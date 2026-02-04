import os
import glob
import xml.etree.ElementTree as ET
import numpy as np
import cv2
from typing import List, Tuple, Dict, Optional
from .preprocessing import binarize_image, thin_image
from .vectorization import StrokeVectorizer

class IAMOfflineParser:
    """
    Handles the IAM Offline Dataset (Images + XML Metadata).
    Since we lack native online stroke data, this parser:
    1. Reads the XML to get the Ground Truth text (transcription) and Word IDs.
    2. Loads the corresponding Image for the Word.
    3. Synthesizes 'Online' strokes using Skeletonization + configurable tracing.
    """
    def __init__(self, data_root="data", vectorization_method: str = "dfs"):
        self.xml_root = os.path.join(data_root, "xml")
        self.img_root = os.path.join(data_root, "images")
        self._xml_cache = {}
        self.vectorization_method = vectorization_method

    def _find_xml_path(self, sample_id: str) -> Optional[str]:
        """
        Finds the XML file. Handles stripping suffixes (Word->Line->Form).
        e.g., 'r03-002-00-00' -> checks 'r03-002-00-00.xml' -> 'r03-002.xml'.
        """
        current_id = sample_id
        while True:
            # Check Nested: a01/a01-000u/ID.xml
            parts = current_id.split('-')
            if len(parts) >= 2:
                top = parts[0]
                sub = f"{parts[0]}-{parts[1]}"
                path = os.path.join(self.xml_root, top, sub, f"{current_id}.xml")
                if os.path.exists(path):
                    return path
                path = os.path.join(self.xml_root, top, f"{current_id}.xml")
                if os.path.exists(path):
                    return path

            # Check Flat: data/xml/ID.xml
            flat_path = os.path.join(self.xml_root, f"{current_id}.xml")
            if os.path.exists(flat_path):
                return flat_path

            # Strip last part to find parent Form ID
            if '-' not in current_id:
                break
            current_id = current_id.rsplit('-', 1)[0]
        
        # Last resort: Recursive (slow)
        print(f"DEBUG: Recursive search for {sample_id} XML...")
        matches = glob.glob(os.path.join(self.xml_root, "**", f"{sample_id}.xml"), recursive=True)
        return matches[0] if matches else None

    def _find_img_path(self, sample_id: str) -> Optional[str]:
        """
        Finds the PNG.
        Checks:
        1. top/sub/id.png (e.g. a01/a01-000u/a01-000u-00-00.png)
        2. top/id.png (e.g. r03/r03-002.png)
        3. Recursive
        """
        parts = sample_id.split('-')
        if len(parts) >= 2:
            top_folder = parts[0]
            sub_folder = f"{parts[0]}-{parts[1]}"
            
            # Deep structure
            path = os.path.join(self.img_root, top_folder, sub_folder, f"{sample_id}.png")
            if os.path.exists(path):
                return path
            
            # Shallow structure
            path = os.path.join(self.img_root, top_folder, f"{sample_id}.png")
            if os.path.exists(path):
                return path

        # Recursive search
        matches = glob.glob(os.path.join(self.img_root, "**", f"{sample_id}.png"), recursive=True)
        return matches[0] if matches else None

    def _extract_words_from_xml(self, xml_path: str) -> List[Dict]:
        """Parses XML and returns list of dicts with 'id', 'text', and bounding box 'x', 'y'."""
        tree = ET.parse(xml_path)
        root = tree.getroot()
        words = []
        for word in root.iter("word"):
            wid = word.attrib.get("id")
            wtext = word.attrib.get("text")
            
            # Extract bounding box from components (cmp tags)
            cmps = list(word.iter("cmp"))
            if not cmps:
                continue
                
            x_min = min(int(c.attrib['x']) for c in cmps)
            y_min = min(int(c.attrib['y']) for c in cmps)
            
            words.append({
                "id": wid, 
                "text": wtext,
                "x": x_min,
                "y": y_min
            })
        return words

    def parse_form(self, form_id: str) -> List[Dict]:
        """
        Returns all words in a form, ordered as in XML.
        Each word dict contains: id, text, x, y, strokes.
        """
        xml_path = self._find_xml_path(form_id)
        if not xml_path:
            raise FileNotFoundError(f"XML not found for form: {form_id}")
            
        word_metadata = self._extract_words_from_xml(xml_path)
        form_data = []
        
        for meta in word_metadata:
            img_path = self._find_img_path(meta['id'])
            if img_path:
                try:
                    strokes = self._synthesize_strokes(img_path)
                    meta['strokes'] = strokes
                    form_data.append(meta)
                except Exception as e:
                    print(f"Warning: Synthesizing strokes for {meta['id']} failed: {e}")
                    
        return form_data

    def parse_sample(self, sample_id: str) -> Tuple[List[List[Tuple[int, int]]], str]:
        """
        Returns (strokes, text) for the given ID.
        If ID is a Form/Line, it returns the first found Word image.
        If ID is a Word, it returns that Word.
        """
        # 1. Find XML
        xml_path = self._find_xml_path(sample_id)
        if not xml_path:
            raise FileNotFoundError(f"XML not found for ID: {sample_id}")
            
        print(f"DEBUG: XML found at {xml_path}")
        
        # 2. Extract Word Metadata
        words = self._extract_words_from_xml(xml_path)
        if not words:
            raise ValueError(f"No words found in XML {xml_path}")

        # 3. Determine Target Word
        # If the sample_id matches a specific word, use it.
        # Otherwise, iterate words until we find one with an image.
        target_words = [w for w in words if w['id'] == sample_id]
        
        if target_words:
            candidates = target_words
        else:
            candidates = words # Try all words (e.g. if sample_id was Form ID)

        for cand in candidates:
            wid = cand['id']
            wtext = cand['text']
            
            img_path = self._find_img_path(wid)
            if img_path:
                print(f"DEBUG: Found image for word '{wid}' ('{wtext}') at {img_path}")
                # Synthesize
                strokes = self._synthesize_strokes(img_path)
                return strokes, wtext
        
        raise FileNotFoundError(f"Could not find any word images for {sample_id} in {self.img_root}")

    def _synthesize_strokes(self, img_path: str):
        # Ensure path is valid for cv2
        if not os.path.exists(img_path):
             raise FileNotFoundError(f"Image path does not exist: {img_path}")
             
        binary = binarize_image(img_path)
        skeleton = thin_image(binary)
        vectorizer = StrokeVectorizer(skeleton)
        return vectorizer.get_strokes(method=self.vectorization_method)
