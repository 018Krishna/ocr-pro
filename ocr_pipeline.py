import cv2
import numpy as np
import easyocr
import re
import os
import sys
from presidio_analyzer import AnalyzerEngine, PatternRecognizer, Pattern

class MedicalOCRRedactor:
    def __init__(self, use_gpu=False):
        """
        Initializes the ocr reader and pii analyzer.
        """
        print("Loading ocr model and PII analyzer... (This may take a minute)")
        
        
        self.reader = easyocr.Reader(['en'], gpu=use_gpu)
        
        
        self.analyzer = AnalyzerEngine()
        
        # add custom Regex patern
        
        ipd_pattern = Pattern(name="ipd_pattern", regex=r"\b\d{9,12}\b", score=0.6)
        ipd_recognizer = PatternRecognizer(supported_entity="MEDICAL_ID", patterns=[ipd_pattern])
        self.analyzer.registry.add_recognizer(ipd_recognizer)

    def preprocess_image(self, image_path):
        """
        Reads and cleans the image for better ocf results.
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found at: {image_path}")
            
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not read image format at: {image_path}")
        
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        
        denoised = cv2.fastNlMeansDenoising(gray, h=10, templateWindowSize=7, searchWindowSize=21)
        
        
        normalized = cv2.normalize(denoised, None, 0, 255, cv2.NORM_MINMAX)
        
        return img, normalized

    def extract_text_with_boxes(self, processed_image):
        """
        Returns a list of tupes: (bounding_box, text, confidence)
        """
        
        results = self.reader.readtext(processed_image, detail=1, paragraph=False)
        return results

    def detect_pii(self, full_text):
        """
        Uses Presidio to find indices of sensitive entities in the text string.
        """
        
        results = self.analyzer.analyze(
            text=full_text,
            entities=["PERSON", "DATE_TIME", "PHONE_NUMBER", "AGE", "MEDICAL_ID", "LOCATION"],
            language='en'
        )
        return results

    def redact_image(self, original_image, ocr_results, pii_results, full_text):
        """
        Draws black boxes over the image areas that correspond to PII.
        """
        redacted_image = original_image.copy()
        
        
        for entity in pii_results:
            detected_pii_text = full_text[entity.start:entity.end]
            entity_type = entity.entity_type
            
            
            for (bbox, text_chunk, conf) in ocr_results:
                
                
                if detected_pii_text in text_chunk or text_chunk in detected_pii_text:
                    
                    
                    (tl, tr, br, bl) = bbox
                    top_left = (int(tl[0]), int(tl[1]))
                    bottom_right = (int(br[0]), int(br[1]))
                    
                    
                    cv2.rectangle(redacted_image, top_left, bottom_right, (0, 0, 0), -1)
                    
                    
                    label = f"{entity_type}"
                    cv2.putText(redacted_image, label, (top_left[0], top_left[1] - 5), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)

        return redacted_image

    def run_pipeline(self, image_path, output_path):
        print(f"\n--- Processing: {image_path} ---")
        
        
        original_img, processed_img = self.preprocess_image(image_path)
        
        
        print("Running OCR...")
        ocr_results = self.extract_text_with_boxes(processed_img)
        
       
        full_text_list = [res[1] for res in ocr_results]
        full_text_str = " ".join(full_text_list)
        print(f"Extracted Text Snippet: {full_text_str[:100]}...")
        
        
        print("Analyzing for pii...")
        
        pii_results = self.detect_pii(full_text_str)
        print(f"Found {len(pii_results)} sensitive entities.")
        
        
        print("Redacting image...")
        final_image = self.redact_image(original_img, ocr_results, pii_results, full_text_str)
        
        
        cv2.imwrite(output_path, final_image)
        print(f"Success! Output saved to: {output_path}")

#
if __name__ == "__main__":
    
    input_filename = "page_35.jpg" # you can change according to the image for ocr ecxtraction
    input_path =  os.path.join("data", input_filename)
    output_path = os.path.join("data", "redacted_" + input_filename)

    try:
        
        if not os.path.exists(input_path):
            print (f"Error: {input_path} not found.")
            print ("Please ensure your folder structure is correct:")
            print("  medical_ocr_project/")
            print("  ├── data/")
            print(f"  │   └── {input_filename}")
            print("  └── ocr_pipeline.py")
        else:
            


            pipeline = MedicalOCRRedactor(use_gpu=False)
            pipeline.run_pipeline(input_path, output_path)
            
    except Exception as e:
        print(f"An error occurred: {e}")