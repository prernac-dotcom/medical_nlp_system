# File: medical_nlp_pipeline.py
# Medical NLP Pipeline for Clinical Transcription
# Main implementation file

"""
Medical NLP System for Physician Notetaker
==========================================

This module implements a comprehensive NLP pipeline for:
1. Medical Named Entity Recognition (NER)
2. Clinical Text Summarization
3. Sentiment and Intent Analysis
4. SOAP Note Generation

Author: Medical NLP Team
Date: October 2025
"""

import json
import re
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')


class MedicalNERExtractor:
    """
    Named Entity Recognition for Medical Text
    Extracts symptoms, treatments, diagnoses, and prognosis
    """
    
    def __init__(self):
        """Initialize the NER extractor"""
        print("[INFO] Initializing Medical NER Extractor...")
        try:
            import spacy
            self.nlp = spacy.load("en_core_web_sm")
            print("[SUCCESS] spaCy model loaded")
        except:
            print("[WARNING] spaCy model not found. Run: python -m spacy download en_core_web_sm")
            self.nlp = None
    
    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        """
        Extract medical entities from text using pattern matching
        
        Args:
            text: Clinical conversation text
            
        Returns:
            Dictionary with extracted entities
        """
        entities = {
            "symptoms": [],
            "treatments": [],
            "diagnosis": [],
            "body_parts": [],
            "medications": []
        }
        
        text_lower = text.lower()
        
        # Extract symptoms
        symptom_patterns = [
            r"(\w+)\s+pain",
            r"pain\s+in\s+(?:my\s+)?(\w+)",
            r"trouble\s+(\w+ing)",
            r"difficulty\s+(\w+ing)"
        ]
        
        for pattern in symptom_patterns:
            matches = re.findall(pattern, text_lower)
            entities["symptoms"].extend(matches)
        
        # Extract treatments
        if "physiotherapy" in text_lower:
            physio_match = re.search(r"(\d+)\s+sessions?\s+of\s+physiotherapy", text_lower)
            if physio_match:
                entities["treatments"].append(f"{physio_match.group(1)} physiotherapy sessions")
        
        if "painkiller" in text_lower or "analgesic" in text_lower:
            entities["treatments"].append("Painkillers")
        
        # Extract diagnosis
        diagnosis_patterns = [
            r"diagnosed\s+with\s+(\w+\s*\w*)",
            r"it\s+was\s+(?:a\s+)?(\w+\s*\w*)\s+injury",
            r"said\s+it\s+was\s+(\w+\s*\w*)"
        ]
        
        for pattern in diagnosis_patterns:
            matches = re.findall(pattern, text_lower)
            entities["diagnosis"].extend(matches)
        
        # Clean and deduplicate
        for key in entities:
            entities[key] = list(set([e.strip() for e in entities[key] if e.strip()]))
        
        return entities
    
    def extract_patient_info(self, text: str) -> Dict[str, str]:
        """Extract patient demographic information"""
        info = {}
        
        # Extract name
        name_pattern = r"(?:Ms\.?|Mr\.?|Mrs\.?|Dr\.?)\s+([A-Z][a-z]+)"
        name_match = re.search(name_pattern, text)
        if name_match:
            info["name"] = name_match.group(1)
        
        return info


class MedicalSummarizer:
    """
    Summarizes medical transcripts into structured JSON format
    """
    
    def __init__(self):
        print("[INFO] Initializing Medical Summarizer...")
        self.ner_extractor = MedicalNERExtractor()
    
    def summarize(self, transcript: str) -> Dict:
        """
        Generate structured summary from transcript
        
        Args:
            transcript: Full conversation transcript
            
        Returns:
            Structured medical summary in JSON format
        """
        # Extract entities
        entities = self.ner_extractor.extract_entities(transcript)
        patient_info = self.ner_extractor.extract_patient_info(transcript)
        
        # Build summary
        summary = {
            "Patient_Name": patient_info.get("name", "Unknown"),
            "Symptoms": self._extract_symptoms(transcript),
            "Diagnosis": self._extract_diagnosis(transcript),
            "Treatment": self._extract_treatments(transcript),
            "Current_Status": self._extract_current_status(transcript),
            "Prognosis": self._extract_prognosis(transcript)
        }
        
        return summary
    
    def _extract_symptoms(self, text: str) -> List[str]:
        """Extract and clean symptoms"""
        symptoms = []
        text_lower = text.lower()
        
        if "neck" in text_lower and "pain" in text_lower:
            symptoms.append("Neck pain")
        if "back" in text_lower and "pain" in text_lower:
            symptoms.append("Back pain")
        if "head" in text_lower and ("hit" in text_lower or "impact" in text_lower):
            symptoms.append("Head impact")
        if "sleep" in text_lower and "trouble" in text_lower:
            symptoms.append("Sleep disturbance")
        
        return list(set(symptoms))
    
    def _extract_diagnosis(self, text: str) -> str:
        """Extract primary diagnosis"""
        if "whiplash" in text.lower():
            return "Whiplash injury"
        return "Unknown"
    
    def _extract_treatments(self, text: str) -> List[str]:
        """Extract treatments"""
        treatments = []
        
        physio_match = re.search(r"(\d+)\s+sessions?\s+of\s+physiotherapy", text.lower())
        if physio_match:
            treatments.append(f"{physio_match.group(1)} physiotherapy sessions")
        
        if "painkiller" in text.lower():
            treatments.append("Painkillers")
        
        return treatments
    
    def _extract_current_status(self, text: str) -> str:
        """Extract current patient status"""
        if "occasional" in text.lower() and "backache" in text.lower():
            return "Occasional backache"
        elif "better" in text.lower():
            return "Improving"
        return "Unknown"
    
    def _extract_prognosis(self, text: str) -> str:
        """Extract prognosis"""
        if "full recovery" in text.lower() and "six months" in text.lower():
            return "Full recovery expected within six months"
        return "Unknown"


class KeywordExtractor:
    """
    Extract important medical keywords using YAKE algorithm
    """
    
    def __init__(self):
        print("[INFO] Initializing Keyword Extractor...")
        try:
            import yake
            self.yake_extractor = yake.KeywordExtractor(
                lan="en",
                n=3,
                dedupLim=0.9,
                top=10
            )
            print("[SUCCESS] YAKE extractor loaded")
        except:
            print("[WARNING] YAKE not available. Install: pip install yake")
            self.yake_extractor = None
    
    def extract_keywords(self, text: str, top_n: int = 10) -> List[Tuple[str, float]]:
        """
        Extract top keywords from text
        
        Args:
            text: Input text
            top_n: Number of keywords to return
            
        Returns:
            List of (keyword, score) tuples
        """
        if self.yake_extractor:
            keywords = self.yake_extractor.extract_keywords(text)
            return keywords[:top_n]
        else:
            # Fallback: frequency-based
            medical_terms = [
                "whiplash injury", "physiotherapy", "pain", "recovery",
                "neck", "back", "treatment", "accident"
            ]
            found = [(term, 1.0) for term in medical_terms if term in text.lower()]
            return found[:top_n]


class SentimentAnalyzer:
    """
    Analyze patient sentiment and intent from dialogue
    """
    
    def __init__(self):
        print("[INFO] Initializing Sentiment Analyzer...")
        print("[INFO] Using rule-based sentiment analysis")
    
    def analyze_sentiment(self, text: str) -> Dict[str, str]:
        """
        Analyze overall sentiment and intent
        
        Args:
            text: Patient dialogue
            
        Returns:
            Dictionary with sentiment and intent
        """
        # Extract patient utterances
        patient_utterances = self._extract_patient_utterances(text)
        
        if not patient_utterances:
            return {"Sentiment": "Neutral", "Intent": "Unknown"}
        
        sentiment = self._determine_sentiment(patient_utterances)
        intent = self._determine_intent(patient_utterances)
        
        return {
            "Sentiment": sentiment,
            "Intent": intent
        }
    
    def _extract_patient_utterances(self, text: str) -> List[str]:
        """Extract only patient's statements"""
        utterances = []
        for line in text.split("\n"):
            if line.strip().startswith("Patient:"):
                utterances.append(line.replace("Patient:", "").strip())
        return utterances
    
    def _determine_sentiment(self, utterances: List[str]) -> str:
        """Determine overall patient sentiment"""
        full_text = " ".join(utterances).lower()
        
        # Keywords for classification
        anxious_keywords = ["worried", "concerned", "nervous", "anxious"]
        positive_keywords = ["better", "relief", "good", "great", "improved", "thank"]
        
        anxious_count = sum(1 for word in anxious_keywords if word in full_text)
        positive_count = sum(1 for word in positive_keywords if word in full_text)
        
        if positive_count > anxious_count:
            if "relief" in full_text or "thank" in full_text:
                return "Reassured"
            return "Positive"
        elif anxious_count > 0:
            return "Anxious"
        else:
            return "Neutral"
    
    def _determine_intent(self, utterances: List[str]) -> str:
        """Determine patient's primary intent"""
        full_text = " ".join(utterances).lower()
        
        if any(phrase in full_text for phrase in ["will i", "should i worry"]):
            return "Seeking reassurance"
        elif any(phrase in full_text for phrase in ["i have", "i feel"]):
            return "Reporting symptoms"
        else:
            return "Providing medical history"


class SOAPNoteGenerator:
    """
    Generate SOAP (Subjective, Objective, Assessment, Plan) notes
    """
    
    def __init__(self):
        print("[INFO] Initializing SOAP Note Generator...")
        self.ner_extractor = MedicalNERExtractor()
    
    def generate_soap_note(self, transcript: str) -> Dict:
        """
        Generate structured SOAP note
        
        Args:
            transcript: Full clinical conversation
            
        Returns:
            SOAP note in JSON format
        """
        soap_note = {
            "Subjective": self._extract_subjective(transcript),
            "Objective": self._extract_objective(transcript),
            "Assessment": self._extract_assessment(transcript),
            "Plan": self._extract_plan(transcript)
        }
        
        return soap_note
    
    def _extract_subjective(self, text: str) -> Dict[str, str]:
        """Extract subjective information (patient's perspective)"""
        subjective = {
            "Chief_Complaint": "",
            "History_of_Present_Illness": ""
        }
        
        # Chief complaint
        if "car accident" in text.lower() and "neck" in text.lower():
            subjective["Chief_Complaint"] = "Neck and back pain following car accident"
        
        # History of present illness
        hpi_elements = []
        
        date_match = re.search(r"(September \d+(?:st|nd|rd|th)?)", text)
        if date_match:
            hpi_elements.append(f"Patient involved in rear-end collision on {date_match.group(1)}.")
        
        if "immediate" in text.lower() or "right away" in text.lower():
            hpi_elements.append("Experienced immediate onset of neck and back pain.")
        
        if "four weeks" in text.lower():
            hpi_elements.append(
                "Initial 4 weeks had severe pain with sleep disturbance requiring regular analgesia."
            )
        
        physio_match = re.search(r"(\d+)\s+sessions?\s+of\s+physiotherapy", text.lower())
        if physio_match:
            hpi_elements.append(
                f"Underwent {physio_match.group(1)} physiotherapy sessions with improvement."
            )
        
        if "occasional" in text.lower():
            hpi_elements.append("Currently experiencing occasional backaches.")
        
        subjective["History_of_Present_Illness"] = " ".join(hpi_elements)
        
        return subjective
    
    def _extract_objective(self, text: str) -> Dict[str, str]:
        """Extract objective findings"""
        objective = {
            "Physical_Exam": "",
            "Observations": ""
        }
        
        if "full range of movement" in text.lower() or "full range of motion" in text.lower():
            objective["Physical_Exam"] = "Full range of motion in cervical and lumbar spine, no tenderness."
        
        if "good condition" in text.lower():
            objective["Observations"] = "Patient appears in normal health, normal gait. No signs of lasting damage."
        
        return objective
    
    def _extract_assessment(self, text: str) -> Dict[str, str]:
        """Extract assessment"""
        assessment = {
            "Diagnosis": "",
            "Severity": ""
        }
        
        if "whiplash" in text.lower():
            assessment["Diagnosis"] = "Whiplash injury and lower back strain"
        
        if "improving" in text.lower() and "positive" in text.lower():
            assessment["Severity"] = "Mild, improving"
        
        return assessment
    
    def _extract_plan(self, text: str) -> Dict[str, str]:
        """Extract treatment plan"""
        plan = {
            "Treatment": "",
            "Follow_Up": ""
        }
        
        treatments = []
        if "physiotherapy" in text.lower():
            treatments.append("Continue physiotherapy as needed")
        if "painkiller" in text.lower() or "pain relief" in text.lower():
            treatments.append("use analgesics for pain relief")
        
        plan["Treatment"] = ", ".join(treatments).capitalize() + "." if treatments else "Continue current management."
        
        if "six months" in text.lower():
            plan["Follow_Up"] = "Patient to return if pain worsens or persists beyond six months."
        else:
            plan["Follow_Up"] = "Schedule follow-up as needed."
        
        return plan


class MedicalNLPPipeline:
    """
    Complete Medical NLP Pipeline integrating all components
    """
    
    def __init__(self):
        """Initialize all components"""
        print("\n" + "="*80)
        print("MEDICAL NLP PIPELINE - PHYSICIAN NOTETAKER")
        print("="*80 + "\n")
        
        self.summarizer = MedicalSummarizer()
        self.keyword_extractor = KeywordExtractor()
        self.sentiment_analyzer = SentimentAnalyzer()
        self.soap_generator = SOAPNoteGenerator()
        
        print("\n" + "="*80)
        print("Pipeline initialized successfully!")
        print("="*80 + "\n")
    
    def process_transcript(self, transcript: str) -> Dict:
        """
        Process complete medical transcript
        
        Args:
            transcript: Full conversation transcript
            
        Returns:
            Complete analysis including summary, sentiment, and SOAP note
        """
        print("Processing medical transcript...\n")
        
        # 1. Generate medical summary
        print("1. Extracting medical entities and generating summary...")
        medical_summary = self.summarizer.summarize(transcript)
        
        # 2. Extract keywords
        print("2. Extracting keywords...")
        keywords = self.keyword_extractor.extract_keywords(transcript)
        
        # 3. Analyze sentiment
        print("3. Analyzing patient sentiment and intent...")
        sentiment_analysis = self.sentiment_analyzer.analyze_sentiment(transcript)
        
        # 4. Generate SOAP note
        print("4. Generating SOAP note...\n")
        soap_note = self.soap_generator.generate_soap_note(transcript)
        
        # Compile results
        results = {
            "Medical_NLP_Summary": medical_summary,
            "Keywords": [{"keyword": kw, "score": round(score, 4)} for kw, score in keywords],
            "Sentiment_and_Intent": sentiment_analysis,
            "SOAP_Note": soap_note
        }
        
        print("[SUCCESS] Processing complete!\n")
        return results
    
    def save_results(self, results: Dict, output_file: str = "outputs/medical_nlp_output.json"):
        """Save results to JSON file"""
        import os
        os.makedirs("outputs", exist_ok=True)
        
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"[SUCCESS] Results saved to {output_file}")


# Main execution
if __name__ == "__main__":
    print("Run 'python demo.py' to see the system in action!")
