# File: test_pipeline.py
# Test script for Medical NLP Pipeline

"""
Test Script for Medical NLP System
===================================

Simple tests to verify the pipeline is working correctly.

Usage: python test_pipeline.py
"""

import json
from medical_nlp_pipeline import (
    MedicalNERExtractor,
    MedicalSummarizer,
    KeywordExtractor,
    SentimentAnalyzer,
    SOAPNoteGenerator,
    MedicalNLPPipeline
)


def test_ner_extractor():
    """Test NER extraction"""
    print("\n[TEST 1] Testing NER Extractor...")
    
    ner = MedicalNERExtractor()
    text = "Patient has neck pain and back pain. Received 10 sessions of physiotherapy."
    
    entities = ner.extract_entities(text)
    
    assert len(entities['symptoms']) > 0, "Should extract symptoms"
    assert len(entities['treatments']) > 0, "Should extract treatments"
    
    print("NER Extractor working correctly")
    print(f"  Extracted symptoms: {entities['symptoms']}")
    print(f"  Extracted treatments: {entities['treatments']}")


def test_summarizer():
    """Test medical summarizer"""
    print("\n[TEST 2] Testing Medical Summarizer...")
    
    summarizer = MedicalSummarizer()
    text = "Ms. Jones has whiplash injury. She had neck pain and back pain."
    
    summary = summarizer.summarize(text)
    
    assert summary['Patient_Name'] is not None, "Should extract patient name"
    assert summary['Diagnosis'] is not None, "Should extract diagnosis"
    
    print("Summarizer working correctly")
    print(f"  Patient: {summary['Patient_Name']}")
    print(f"  Diagnosis: {summary['Diagnosis']}")


def test_keyword_extractor():
    """Test keyword extraction"""
    print("\n[TEST 3] Testing Keyword Extractor...")
    
    extractor = KeywordExtractor()
    text = "Patient experienced whiplash injury after car accident. Received physiotherapy treatment."
    
    keywords = extractor.extract_keywords(text, top_n=5)
    
    assert len(keywords) > 0, "Should extract keywords"
    
    print("Keyword Extractor working correctly")
    print(f"  Top keywords: {[kw for kw, score in keywords[:3]]}")


def test_sentiment_analyzer():
    """Test sentiment analysis"""
    print("\n[TEST 4] Testing Sentiment Analyzer...")
    
    analyzer = SentimentAnalyzer()
    text = """
    Patient: I'm feeling much better now.
    Physician: That's good to hear.
    Patient: Thank you doctor, that's a relief!
    """
    
    result = analyzer.analyze_sentiment(text)
    
    assert 'Sentiment' in result, "Should return sentiment"
    assert 'Intent' in result, "Should return intent"
    
    print("Sentiment Analyzer working correctly")
    print(f"  Sentiment: {result['Sentiment']}")
    print(f"  Intent: {result['Intent']}")


def test_soap_generator():
    """Test SOAP note generation"""
    print("\n[TEST 5] Testing SOAP Note Generator...")
    
    generator = SOAPNoteGenerator()
    text = """
    Patient: I had a car accident on September 1st. My neck and back hurt.
    Physician: Let me examine you.
    [Physical Examination Conducted]
    Physician: Everything looks good. Full range of motion.
    """
    
    soap = generator.generate_soap_note(text)
    
    assert 'Subjective' in soap, "Should have Subjective section"
    assert 'Objective' in soap, "Should have Objective section"
    assert 'Assessment' in soap, "Should have Assessment section"
    assert 'Plan' in soap, "Should have Plan section"
    
    print("SOAP Generator working correctly")
    print(f"  Sections: {list(soap.keys())}")


def test_full_pipeline():
    """Test complete pipeline"""
    print("\n[TEST 6] Testing Full Pipeline...")
    
    pipeline = MedicalNLPPipeline()
    
    sample_text = """
    Physician: How are you feeling, Ms. Jones?
    Patient: I have neck pain after a car accident.
    Physician: Let me examine you.
    Patient: Thank you doctor, I'm feeling better now.
    """
    
    results = pipeline.process_transcript(sample_text)
    
    assert 'Medical_NLP_Summary' in results, "Should have summary"
    assert 'Keywords' in results, "Should have keywords"
    assert 'Sentiment_and_Intent' in results, "Should have sentiment"
    assert 'SOAP_Note' in results, "Should have SOAP note"
    
    print("Full Pipeline working correctly")
    print(f"  All components integrated successfully")


def run_all_tests():
    """Run all tests"""
    print("="*80)
    print("RUNNING MEDICAL NLP PIPELINE TESTS")
    print("="*80)
    
    try:
        test_ner_extractor()
        test_summarizer()
        test_keyword_extractor()
        test_sentiment_analyzer()
        test_soap_generator()
        test_full_pipeline()
        
        print("\n" + "="*80)
        print("ALL TESTS PASSED!")
        print("="*80 + "\n")
        
        return True
        
    except AssertionError as e:
        print(f"\nTEST FAILED: {str(e)}")
        return False
    except Exception as e:
        print(f"\nERROR: {str(e)}")
        return False


if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1)
