import os
import threading
import google.generativeai as genai

# Global state for LaMini model loading
_pipeline = None
_model_loading_error = None
_is_loading = False
_load_lock = threading.Lock()

def get_loading_status() -> dict:
    """Returns the current loading status of the local LaMini model."""
    global _pipeline, _model_loading_error, _is_loading
    if _pipeline is not None:
        return {"status": "loaded", "message": "Model loaded and running locally."}
    elif _is_loading:
        return {"status": "loading", "message": "Model is downloading/loading in the background (~3GB). Please wait..."}
    elif _model_loading_error:
        return {"status": "failed", "message": f"Failed to load: {_model_loading_error}. App will use Gemini fallback."}
    else:
        return {"status": "idle", "message": "Model has not started loading yet."}

def load_lamini_model():
    """Initializes the local LaMini-Flan-T5-783M pipeline."""
    global _pipeline, _model_loading_error, _is_loading
    
    with _load_lock:
        if _pipeline is not None or _is_loading:
            return
        
        _is_loading = True
        _model_loading_error = None
        print("Starting local LaMini-Flan-T5-783M model initialization...")
        
        try:
            from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
            import torch
            
            model_name = "MBZUAI/LaMini-Flan-T5-783M"
            
            # Choose device: GPU (0) if CUDA is available, otherwise CPU (-1)
            device = 0 if torch.cuda.is_available() else -1
            print(f"Loading {model_name} on device: {'GPU' if device == 0 else 'CPU'}")
            
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
            
            _pipeline = pipeline(
                "text2text-generation",
                model=model,
                tokenizer=tokenizer,
                device=device
            )
            print("LaMini-Flan-T5-783M model successfully loaded!")
        except Exception as e:
            _model_loading_error = str(e)
            print(f"Error loading LaMini-Flan-T5-783M: {e}")
        finally:
            _is_loading = False

def start_loading_in_background():
    """Triggers the loading of LaMini on a background thread to prevent app startup block."""
    thread = threading.Thread(target=load_lamini_model, daemon=True)
    thread.start()

def get_explanation(concept: str, depth: str = "medium") -> dict:
    """
    Explains a concept using LaMini-Flan-T5-783M.
    Falls back to Gemini 1.5 Pro if loading fails or isn't complete.
    """
    global _pipeline, _model_loading_error
    
    # Try using LaMini-Flan-T5-783M first
    if _pipeline is not None:
        try:
            # Formulate instruction prompt
            prompt = f"Please explain the following concept in detail: {concept}. Depth level: {depth}."
            
            # Generate explanation
            res = _pipeline(prompt, max_new_tokens=512, do_sample=True, temperature=0.7)
            explanation = res[0]['generated_text']
            
            return {
                "success": True,
                "model": "LaMini-Flan-T5-783M (Local)",
                "explanation": explanation,
                "note": "Successfully generated locally using LaMini-Flan-T5-783M."
            }
        except Exception as e:
            print(f"Error during LaMini inference: {e}. Falling back to Gemini.")
            # Fall through to Gemini fallback
    
    # Fallback to Gemini 1.5 Pro
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        status_msg = get_loading_status()["message"]
        return {
            "success": False,
            "model": "None",
            "explanation": f"Concept explanation is currently unavailable.\nLocal model status: {status_msg}\nGEMINI_API_KEY environment variable is not configured.",
            "note": "Error: Both local model inference and Gemini fallback failed."
        }
    
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-2.5-flash')
        
        prompt = f"""You are EduGenie, a professional AI educational tutor.
Explain the following concept in detail:
Concept: {concept}
Desired Depth: {depth}

Format the explanation beautifully with clear headings, lists, and markdown formatting. 
Include a simple analogy or real-world example to clarify the concept.
"""
        
        response = model.generate_content(prompt)
        return {
            "success": True,
            "model": "Gemini 1.5 Pro (Fallback)",
            "explanation": response.text,
            "note": f"Generated via Gemini 1.5 Pro fallback (Local model status: {get_loading_status()['status']})."
        }
    except Exception as e:
        return {
            "success": False,
            "model": "None",
            "explanation": f"Failed to retrieve concept explanation. Error: {str(e)}",
            "note": "Error: Gemini API fallback invocation failed."
        }
