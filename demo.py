# File: demo.py
# Demo script to run the Medical NLP Pipeline with sample conversation

"""
Demo Script for Medical NLP System
===================================

This script demonstrates the complete Medical NLP pipeline
using the sample physician-patient conversation from the assignment.

Usage: python demo.py
"""

import json
import sys

# Import the main pipeline
try:
    from medical_nlp_pipeline import MedicalNLPPipeline
except ImportError:
    print("[ERROR] Could not import medical_nlp_pipeline.py")
    print("Make sure medical_nlp_pipeline.py is in the same directory")
    sys.exit(1)


# Sample conversation from the assignment
SAMPLE_CONVERSATION = """Physician: Good morning, Ms. Jones. How are you feeling today?
Patient: Good morning, doctor. I'm doing better, but I still have some discomfort now and then.
Physician: I understand you were in a car accident last September. Can you walk me through what happened?
Patient: Yes, it was on September 1st, around 12:30 in the afternoon. I was driving from Cheadle Hulme to Manchester when I had to stop in traffic. Out of nowhere, another car hit me from behind, which pushed my car into the one in front.
Physician: That sounds like a strong impact. Were you wearing your seatbelt?
Patient: Yes, I always do.
Physician: What did you feel immediately after the accident?
Patient: At first, I was just shocked. But then I realized I had hit my head on the steering wheel, and I could feel pain in my neck and back almost right away.
Physician: Did you seek medical attention at that time?
Patient: Yes, I went to Moss Bank Accident and Emergency. They checked me over and said it was a whiplash injury, but they didn't do any X-rays. They just gave me some advice and sent me home.
Physician: How did things progress after that?
Patient: The first four weeks were rough. My neck and back pain were really bad—I had trouble sleeping and had to take painkillers regularly. It started improving after that, but I had to go through ten sessions of physiotherapy to help with the stiffness and discomfort.
Physician: That makes sense. Are you still experiencing pain now?
Patient: It's not constant, but I do get occasional backaches. It's nothing like before, though.
Physician: That's good to hear. Have you noticed any other effects, like anxiety while driving or difficulty concentrating?
Patient: No, nothing like that. I don't feel nervous driving, and I haven't had any emotional issues from the accident.
Physician: And how has this impacted your daily life? Work, hobbies, anything like that?
Patient: I had to take a week off work, but after that, I was back to my usual routine. It hasn't really stopped me from doing anything.
Physician: That's encouraging. Let's go ahead and do a physical examination to check your mobility and any lingering pain.
[Physical Examination Conducted]
Physician: Everything looks good. Your neck and back have a full range of movement, and there's no tenderness or signs of lasting damage. Your muscles and spine seem to be in good condition.
Patient: That's a relief!
Physician: Yes, your recovery so far has been quite positive. Given your progress, I'd expect you to make a full recovery within six months of the accident. There are no signs of long-term damage or degeneration.
Patient: That's great to hear. So, I don't need to worry about this affecting me in the future?
Physician: That's right. I don't foresee any long-term impact on your work or daily life. If anything changes or you experience worsening symptoms, you can always come back for a follow-up. But at this point, you're on track for a full recovery.
Patient: Thank you, doctor. I appreciate it.
Physician: You're very welcome, Ms. Jones. Take care, and don't hesitate to reach out if you need anything."""


def print_section(title: str):
    """Print a formatted section header"""
    print("\n" + "="*80)
    print(f"  {title}")
    print("="*80 + "\n")


def main():
    """Main demo function"""
    print_section("MEDICAL NLP SYSTEM - DEMO")
    
    print("This demo will process the sample physician-patient conversation")
    print("and extract medical information, analyze sentiment, and generate a SOAP note.\n")
    
    # Initialize pipeline
    print("Initializing Medical NLP Pipeline...")
    pipeline = MedicalNLPPipeline()
    
    # Process the transcript
    print_section("PROCESSING TRANSCRIPT")
    results = pipeline.process_transcript(SAMPLE_CONVERSATION)
    
    # Display results
    print_section("RESULTS")
    
    # 1. Medical Summary
    print("MEDICAL NLP SUMMARY")
    print("-" * 80)
    print(json.dumps(results["Medical_NLP_Summary"], indent=2))
    
    # 2. Keywords
    print("\n\nEXTRACTED KEYWORDS")
    print("-" * 80)
    for item in results["Keywords"][:5]:
        print(f"  • {item['keyword']:<30} (score: {item['score']:.4f})")
    
    # 3. Sentiment & Intent
    print("\n\nSENTIMENT & INTENT ANALYSIS")
    print("-" * 80)
    print(json.dumps(results["Sentiment_and_Intent"], indent=2))
    
    # 4. SOAP Note
    print("\n\nSOAP NOTE")
    print("-" * 80)
    print(json.dumps(results["SOAP_Note"], indent=2))
    
    # Save results
    print_section("SAVING RESULTS")
    
    # Save full results
    pipeline.save_results(results, "outputs/medical_nlp_output.json")
    
    # Save individual components
    with open("outputs/summary.json", "w") as f:
        json.dump(results["Medical_NLP_Summary"], f, indent=2)
    print("[SUCCESS] Summary saved to outputs/summary.json")
    
    with open("outputs/soap_note.json", "w") as f:
        json.dump(results["SOAP_Note"], f, indent=2)
    print("[SUCCESS] SOAP note saved to outputs/soap_note.json")
    
    print_section("DEMO COMPLETE")
    print("All results saved to the 'outputs/' directory")
    print("Check the following files:")
    print("  - outputs/medical_nlp_output.json (complete results)")
    print("  - outputs/summary.json (medical summary)")
    print("  - outputs/soap_note.json (SOAP note)")
    print("\nThank you for using the Medical NLP System!")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
