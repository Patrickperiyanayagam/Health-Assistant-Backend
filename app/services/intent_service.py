import re
import json
from typing import Dict, Any, List, Optional
import spacy
from langdetect import detect
from app.models.schemas import IntentType, HealthEntities, SymptomEntity, LanguageCode
from app.services.model_factory import ModelFactory

class IntentAndEntityService:
    """Service for detecting user intent and extracting health-related entities."""
    
    def __init__(self):
        print("🧠 INTENT SERVICE - Initializing")
        
        # Initialize spaCy model for entity extraction (download with: python -m spacy download en_core_web_sm)
        try:
            self.nlp = spacy.load("en_core_web_sm")
            print("✅ SpaCy model loaded successfully")
        except OSError:
            print("⚠️ SpaCy model not found. Install with: python -m spacy download en_core_web_sm")
            self.nlp = None
        
        # Intent detection keywords and patterns
        self.intent_patterns = {
            IntentType.SYMPTOM_CHECK: [
                r'\b(symptom|feel|pain|hurt|ache|sick|unwell|fever|headache|cough|rash|nausea)\b',
                r'\b(have|experiencing|suffering|feeling)\b.*\b(pain|symptoms|issues)\b',
                r'\b(my.*hurt|my.*pain|my.*ache|my.*sick)\b',
                r'\b(chest pain|stomach ache|back pain|joint pain)\b'
            ],
            IntentType.FAQ: [
                r'\b(what is|what are|how to|how do|can you explain|tell me about)\b',
                r'\b(information about|details about|learn about)\b',
                r'\b(definition of|meaning of|explain)\b'
            ],
            IntentType.VACCINATION: [
                r'\b(vaccine|vaccination|immunization|shot|dose)\b',
                r'\b(covid|flu|hepatitis|measles|polio).*vaccine\b',
                r'\b(when.*vaccinate|where.*vaccine|vaccine.*schedule)\b'
            ],
            IntentType.NEARBY_CENTER: [
                r'\b(near|nearby|close|around|local)\b.*\b(hospital|clinic|doctor|medical|center)\b',
                r'\b(find.*hospital|find.*clinic|find.*doctor)\b',
                r'\b(emergency|urgent care|medical facility)\b'
            ],
            IntentType.GENERAL_HEALTH: [
                r'\b(health|wellness|prevention|diet|exercise|nutrition)\b',
                r'\b(healthy living|lifestyle|maintain health)\b',
                r'\b(tips for|advice for|how to stay)\b'
            ]
        }
        
        # Symptom keywords for entity extraction
        self.symptom_keywords = {
            'fever': ['fever', 'temperature', 'hot', 'burning', 'feverish'],
            'headache': ['headache', 'head pain', 'migraine', 'head ache'],
            'cough': ['cough', 'coughing', 'throat'],
            'rash': ['rash', 'skin', 'itchy', 'red spots', 'bumps'],
            'nausea': ['nausea', 'vomit', 'vomiting', 'sick', 'queasy'],
            'diarrhea': ['diarrhea', 'loose stool', 'stomach', 'bowel'],
            'fatigue': ['tired', 'fatigue', 'exhausted', 'weak', 'weakness'],
            'pain': ['pain', 'ache', 'hurt', 'hurting', 'sore'],
            'breathing': ['breathing', 'breath', 'shortness', 'difficulty breathing'],
            'chest_pain': ['chest pain', 'chest hurt', 'heart pain'],
            'dizziness': ['dizzy', 'dizziness', 'lightheaded', 'faint'],
            'swelling': ['swelling', 'swollen', 'inflammation', 'enlarged']
        }
        
        # Emergency keywords that require immediate attention
        self.emergency_keywords = [
            'chest pain', 'heart attack', 'stroke', 'difficulty breathing', 
            'severe pain', 'blood', 'unconscious', 'emergency', 'urgent',
            'severe headache', 'high fever', 'seizure', 'allergic reaction'
        ]
        
        # Duration extraction patterns
        self.duration_patterns = [
            r'(\d+)\s*(day|days|week|weeks|month|months|hour|hours|year|years)',
            r'since\s*(\d+)\s*(day|days|week|weeks|month|months)',
            r'for\s*(\d+)\s*(day|days|week|weeks|month|months)',
            r'(\d+)\s*days?\s*ago'
        ]
        
        print("✅ Intent and Entity Service initialized")
    
    async def detect_intent_and_extract_entities(
        self, 
        text: str, 
        language: LanguageCode = LanguageCode.ENGLISH
    ) -> Dict[str, Any]:
        """Detect intent and extract entities from user input."""
        try:
            # Normalize text
            text_lower = text.lower().strip()
            
            # Detect intent
            intent = self._detect_intent(text_lower)
            
            # Extract entities
            entities = self._extract_health_entities(text_lower)
            
            # Calculate confidence based on pattern matches
            confidence = self._calculate_confidence(text_lower, intent, entities)
            
            # Detect emergency keywords
            emergency_keywords = self._detect_emergency_keywords(text_lower)
            if emergency_keywords:
                entities.emergency_keywords = emergency_keywords
            
            return {
                "intent": intent,
                "entities": entities,
                "confidence": confidence
            }
            
        except Exception as e:
            print(f"❌ Intent detection failed: {str(e)}")
            return {
                "intent": IntentType.UNKNOWN,
                "entities": HealthEntities(),
                "confidence": 0.0
            }
    
    def _detect_intent(self, text: str) -> IntentType:
        """Detect the primary intent from the text."""
        intent_scores = {}
        
        for intent, patterns in self.intent_patterns.items():
            score = 0
            for pattern in patterns:
                matches = re.findall(pattern, text, re.IGNORECASE)
                score += len(matches)
            intent_scores[intent] = score
        
        # Return the intent with the highest score, or UNKNOWN if no matches
        if max(intent_scores.values()) > 0:
            return max(intent_scores, key=intent_scores.get)
        
        return IntentType.UNKNOWN
    
    def _extract_health_entities(self, text: str) -> HealthEntities:
        """Extract health-related entities from the text."""
        entities = HealthEntities()
        
        # Extract symptoms
        entities.symptoms = self._extract_symptoms(text)
        
        # Extract age
        entities.age = self._extract_age(text)
        
        # Extract gender
        entities.gender = self._extract_gender(text)
        
        # Extract duration
        entities.duration_days = self._extract_duration(text)
        
        # Extract location if mentioned
        entities.location = self._extract_location(text)
        
        return entities
    
    def _extract_symptoms(self, text: str) -> List[SymptomEntity]:
        """Extract symptoms from the text."""
        symptoms = []
        
        for symptom_category, keywords in self.symptom_keywords.items():
            for keyword in keywords:
                if keyword in text:
                    # Look for severity indicators
                    severity = self._extract_severity_for_symptom(text, keyword)
                    
                    symptom = SymptomEntity(
                        name=symptom_category,
                        severity=severity
                    )
                    
                    # Avoid duplicates
                    if not any(s.name == symptom_category for s in symptoms):
                        symptoms.append(symptom)
                    break
        
        return symptoms
    
    def _extract_severity_for_symptom(self, text: str, symptom_keyword: str) -> Optional[str]:
        """Extract severity level for a specific symptom."""
        # Look for severity indicators near the symptom
        severity_patterns = {
            'severe': r'\b(severe|intense|extreme|unbearable|very)\b.*' + symptom_keyword,
            'moderate': r'\b(moderate|medium|quite|fairly)\b.*' + symptom_keyword,
            'mild': r'\b(mild|slight|little|minor)\b.*' + symptom_keyword
        }
        
        for severity, pattern in severity_patterns.items():
            if re.search(pattern, text, re.IGNORECASE):
                return severity
        
        return None
    
    def _extract_age(self, text: str) -> Optional[int]:
        """Extract age from the text."""
        # Age patterns
        age_patterns = [
            r'\b(\d+)\s*year[s]?\s*old\b',
            r'\bage\s*(\d+)\b',
            r'\b(\d+)\s*yo\b',  # 25yo
            r'\bI[\'|\s]*m\s*(\d+)\b'  # I'm 25
        ]
        
        for pattern in age_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                age = int(match.group(1))
                if 0 <= age <= 120:  # Reasonable age range
                    return age
        
        return None
    
    def _extract_gender(self, text: str) -> Optional[str]:
        """Extract gender from the text."""
        gender_patterns = {
            'male': r'\b(male|man|boy|he|his|him)\b',
            'female': r'\b(female|woman|girl|she|her)\b'
        }
        
        for gender, pattern in gender_patterns.items():
            if re.search(pattern, text, re.IGNORECASE):
                return gender
        
        return None
    
    def _extract_duration(self, text: str) -> Optional[int]:
        """Extract duration in days from the text."""
        for pattern in self.duration_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                number = int(match.group(1))
                unit = match.group(2).lower()
                
                # Convert to days
                if 'day' in unit:
                    return number
                elif 'week' in unit:
                    return number * 7
                elif 'month' in unit:
                    return number * 30
                elif 'hour' in unit:
                    return max(1, number // 24)  # Convert hours to days, minimum 1
                elif 'year' in unit:
                    return number * 365
        
        return None
    
    def _extract_location(self, text: str) -> Optional[str]:
        """Extract location mentions from the text."""
        # Use spaCy if available for location extraction
        if self.nlp:
            doc = self.nlp(text)
            for ent in doc.ents:
                if ent.label_ in ['GPE', 'LOC']:  # Geopolitical entity or location
                    return ent.text
        
        return None
    
    def _detect_emergency_keywords(self, text: str) -> List[str]:
        """Detect emergency keywords that require immediate attention."""
        found_keywords = []
        
        for keyword in self.emergency_keywords:
            if keyword in text:
                found_keywords.append(keyword)
        
        return found_keywords
    
    def _calculate_confidence(
        self, 
        text: str, 
        intent: IntentType, 
        entities: HealthEntities
    ) -> float:
        """Calculate confidence score for the intent and entity extraction."""
        confidence = 0.0
        
        # Base confidence for intent detection
        if intent != IntentType.UNKNOWN:
            confidence += 0.3
        
        # Add confidence for extracted entities
        if entities.symptoms:
            confidence += min(0.4, len(entities.symptoms) * 0.1)
        
        if entities.age:
            confidence += 0.1
        
        if entities.duration_days:
            confidence += 0.1
        
        if entities.emergency_keywords:
            confidence += 0.2
        
        # Adjust based on text length and clarity
        word_count = len(text.split())
        if word_count > 5:
            confidence += min(0.1, word_count * 0.01)
        
        return min(1.0, confidence)
    
    def get_intent_explanation(self, intent: IntentType) -> str:
        """Get human-readable explanation of the detected intent."""
        explanations = {
            IntentType.SYMPTOM_CHECK: "User is describing symptoms and seeking medical guidance",
            IntentType.FAQ: "User is asking for general health information",
            IntentType.VACCINATION: "User is inquiring about vaccines or immunization",
            IntentType.NEARBY_CENTER: "User is looking for nearby medical facilities",
            IntentType.GENERAL_HEALTH: "User is asking about general health and wellness topics",
            IntentType.UNKNOWN: "Could not determine the user's intent clearly"
        }
        return explanations.get(intent, "Unknown intent")
    
    async def detect_language(self, text: str) -> LanguageCode:
        """Detect the language of the input text."""
        try:
            detected = detect(text)
            
            # Map common language codes to our enum
            language_map = {
                'en': LanguageCode.ENGLISH,
                'hi': LanguageCode.HINDI,
                'es': LanguageCode.SPANISH,
                'fr': LanguageCode.FRENCH,
                'pt': LanguageCode.PORTUGUESE,
                'ar': LanguageCode.ARABIC,
                'zh': LanguageCode.CHINESE,
                'ja': LanguageCode.JAPANESE,
                'ko': LanguageCode.KOREAN
            }
            
            return language_map.get(detected, LanguageCode.ENGLISH)
            
        except Exception:
            # Default to English if detection fails
            return LanguageCode.ENGLISH