import json
import os
from typing import List, Dict, Any, Optional
from app.models.schemas import (
    SymptomEntity, DiseaseMatch, SymptomCheckResponse, 
    SourceDocument, LanguageCode
)

class SymptomChecker:
    """Rule-based symptom checker with disease matching capabilities."""
    
    def __init__(self):
        print("🩺 SYMPTOM CHECKER - Initializing")
        
        # Disease-symptom mapping database
        self.disease_db = self._initialize_disease_database()
        
        # Urgency assessment rules
        self.urgency_rules = self._initialize_urgency_rules()
        
        print("✅ Symptom Checker initialized with disease database")
    
    def _initialize_disease_database(self) -> Dict[str, Dict[str, Any]]:
        """Initialize the disease-symptom mapping database."""
        return {
            "dengue": {
                "name": "Dengue Fever",
                "symptoms": ["fever", "headache", "pain", "rash", "nausea", "fatigue"],
                "severity_weights": {"fever": 0.9, "headache": 0.8, "pain": 0.7, "rash": 0.6},
                "description": "Mosquito-borne viral infection common in tropical areas",
                "urgency_factors": ["high fever", "severe headache", "bleeding"],
                "recommendations": [
                    "Rest and stay hydrated",
                    "Take paracetamol for fever (avoid aspirin)",
                    "Monitor for warning signs"
                ],
                "warning_signs": ["severe abdominal pain", "persistent vomiting", "bleeding", "difficulty breathing"]
            },
            "malaria": {
                "name": "Malaria",
                "symptoms": ["fever", "headache", "fatigue", "nausea", "diarrhea", "dizziness"],
                "severity_weights": {"fever": 1.0, "headache": 0.7, "fatigue": 0.6, "nausea": 0.5},
                "description": "Parasitic infection transmitted by mosquitoes",
                "urgency_factors": ["high fever", "chills", "severe headache"],
                "recommendations": [
                    "Seek immediate medical attention",
                    "Get tested for malaria",
                    "Start antimalarial treatment if confirmed"
                ],
                "warning_signs": ["altered consciousness", "severe anemia", "respiratory distress"]
            },
            "typhoid": {
                "name": "Typhoid Fever",
                "symptoms": ["fever", "headache", "fatigue", "diarrhea", "nausea", "pain"],
                "severity_weights": {"fever": 0.9, "headache": 0.7, "diarrhea": 0.8, "fatigue": 0.6},
                "description": "Bacterial infection affecting the intestinal tract",
                "urgency_factors": ["prolonged fever", "severe diarrhea", "dehydration"],
                "recommendations": [
                    "Consult a doctor for proper diagnosis",
                    "Maintain hydration",
                    "Take prescribed antibiotics"
                ],
                "warning_signs": ["blood in stool", "severe dehydration", "high fever over 104°F"]
            },
            "influenza": {
                "name": "Influenza (Flu)",
                "symptoms": ["fever", "cough", "headache", "fatigue", "pain", "breathing"],
                "severity_weights": {"fever": 0.8, "cough": 0.7, "headache": 0.6, "fatigue": 0.7},
                "description": "Viral respiratory infection",
                "urgency_factors": ["difficulty breathing", "persistent fever", "severe cough"],
                "recommendations": [
                    "Rest and stay hydrated",
                    "Take over-the-counter medications for symptoms",
                    "Isolate to prevent spread"
                ],
                "warning_signs": ["difficulty breathing", "chest pain", "persistent high fever"]
            },
            "gastroenteritis": {
                "name": "Gastroenteritis",
                "symptoms": ["nausea", "diarrhea", "pain", "fever", "fatigue"],
                "severity_weights": {"nausea": 0.8, "diarrhea": 0.9, "pain": 0.7, "fever": 0.6},
                "description": "Inflammation of the stomach and intestines",
                "urgency_factors": ["severe dehydration", "blood in stool", "persistent vomiting"],
                "recommendations": [
                    "Stay hydrated with oral rehydration solution",
                    "Eat bland foods when tolerated",
                    "Rest and avoid solid foods initially"
                ],
                "warning_signs": ["signs of severe dehydration", "blood in vomit or stool", "severe abdominal pain"]
            },
            "migraine": {
                "name": "Migraine",
                "symptoms": ["headache", "nausea", "dizziness", "pain"],
                "severity_weights": {"headache": 1.0, "nausea": 0.6, "dizziness": 0.5, "pain": 0.8},
                "description": "Recurrent severe headache disorder",
                "urgency_factors": ["severe headache", "visual disturbances", "neurological symptoms"],
                "recommendations": [
                    "Rest in a quiet, dark room",
                    "Apply cold compress to head",
                    "Take prescribed migraine medication"
                ],
                "warning_signs": ["sudden severe headache", "fever with headache", "neurological changes"]
            },
            "hypertension": {
                "name": "High Blood Pressure",
                "symptoms": ["headache", "dizziness", "fatigue", "chest_pain"],
                "severity_weights": {"headache": 0.6, "dizziness": 0.7, "chest_pain": 0.9, "fatigue": 0.5},
                "description": "Elevated blood pressure levels",
                "urgency_factors": ["severe headache", "chest pain", "difficulty breathing"],
                "recommendations": [
                    "Monitor blood pressure regularly",
                    "Take prescribed medications",
                    "Maintain a healthy lifestyle"
                ],
                "warning_signs": ["chest pain", "severe headache", "shortness of breath", "vision problems"]
            }
        }
    
    def _initialize_urgency_rules(self) -> Dict[str, Any]:
        """Initialize urgency assessment rules."""
        return {
            "emergency": {
                "keywords": ["chest pain", "difficulty breathing", "unconscious", "severe bleeding", "stroke symptoms"],
                "conditions": ["heart attack", "stroke", "severe allergic reaction"],
                "message": "⚠️ EMERGENCY: Seek immediate medical attention or call emergency services!"
            },
            "urgent": {
                "keywords": ["high fever", "severe pain", "persistent vomiting", "severe headache"],
                "age_factors": {"children_under_5": 1.5, "elderly_over_65": 1.3},
                "message": "Urgent medical attention recommended within 24 hours"
            },
            "moderate": {
                "duration_days": 3,
                "symptom_count": 3,
                "message": "Consider consulting a healthcare provider"
            },
            "low": {
                "message": "Monitor symptoms and practice self-care. Consult a doctor if symptoms worsen or persist"
            }
        }
    
    async def check_symptoms(
        self,
        symptoms: List[str],
        age: Optional[int] = None,
        gender: Optional[str] = None,
        duration_days: Optional[int] = None,
        additional_info: Optional[str] = None
    ) -> SymptomCheckResponse:
        """Perform symptom checking and return possible conditions."""
        try:
            print(f"🩺 Checking symptoms: {symptoms}")
            
            # Normalize symptoms
            normalized_symptoms = [s.lower().strip() for s in symptoms]
            
            # Score diseases based on symptom matches
            disease_scores = self._score_diseases(normalized_symptoms)
            
            # Create disease matches
            possible_conditions = []
            for disease_id, score_data in disease_scores.items():
                if score_data["score"] > 0.3:  # Minimum threshold
                    disease_match = self._create_disease_match(
                        disease_id, 
                        score_data, 
                        normalized_symptoms,
                        age,
                        duration_days
                    )
                    possible_conditions.append(disease_match)
            
            # Sort by confidence score
            possible_conditions.sort(key=lambda x: x.confidence_score, reverse=True)
            
            # Assess urgency
            urgency_assessment = self._assess_urgency(
                normalized_symptoms, 
                age, 
                duration_days,
                additional_info
            )
            
            # Generate general advice
            general_advice = self._generate_general_advice(
                normalized_symptoms,
                urgency_assessment,
                age
            )
            
            # Check if medical attention is needed
            should_seek_medical = self._should_seek_medical_attention(
                urgency_assessment,
                len(normalized_symptoms),
                duration_days
            )
            
            # Generate emergency warning if needed
            emergency_warning = None
            if urgency_assessment["level"] == "emergency":
                emergency_warning = urgency_assessment["message"]
            
            return SymptomCheckResponse(
                possible_conditions=possible_conditions[:5],  # Top 5 matches
                general_advice=general_advice,
                urgency_assessment=urgency_assessment["level"],
                should_seek_medical_attention=should_seek_medical,
                emergency_warning=emergency_warning,
                sources=[]  # Will be populated by RAG system
            )
            
        except Exception as e:
            print(f"❌ Symptom checking failed: {str(e)}")
            # Return safe fallback response
            return SymptomCheckResponse(
                possible_conditions=[],
                general_advice="Unable to assess symptoms. Please consult a healthcare professional for proper evaluation.",
                urgency_assessment="unknown",
                should_seek_medical_attention=True,
                emergency_warning=None,
                sources=[]
            )
    
    def _score_diseases(self, symptoms: List[str]) -> Dict[str, Dict[str, Any]]:
        """Score diseases based on symptom matches."""
        disease_scores = {}
        
        for disease_id, disease_data in self.disease_db.items():
            disease_symptoms = disease_data["symptoms"]
            severity_weights = disease_data.get("severity_weights", {})
            
            matched_symptoms = []
            total_score = 0.0
            
            for symptom in symptoms:
                if symptom in disease_symptoms:
                    matched_symptoms.append(symptom)
                    weight = severity_weights.get(symptom, 0.5)
                    total_score += weight
            
            if matched_symptoms:
                # Normalize score by number of disease symptoms
                normalized_score = total_score / len(disease_symptoms)
                
                # Boost score for higher match percentage
                match_percentage = len(matched_symptoms) / len(disease_symptoms)
                final_score = normalized_score * (0.7 + 0.3 * match_percentage)
                
                disease_scores[disease_id] = {
                    "score": min(1.0, final_score),
                    "matched_symptoms": matched_symptoms,
                    "match_count": len(matched_symptoms),
                    "total_symptoms": len(disease_symptoms)
                }
        
        return disease_scores
    
    def _create_disease_match(
        self,
        disease_id: str,
        score_data: Dict[str, Any],
        user_symptoms: List[str],
        age: Optional[int],
        duration_days: Optional[int]
    ) -> DiseaseMatch:
        """Create a DiseaseMatch object for a scored disease."""
        disease_data = self.disease_db[disease_id]
        
        # Adjust confidence based on age and duration
        base_confidence = score_data["score"]
        adjusted_confidence = self._adjust_confidence_for_demographics(
            base_confidence, disease_id, age, duration_days
        )
        
        # Determine urgency level
        urgency_level = self._determine_disease_urgency(
            disease_id, user_symptoms, age, duration_days
        )
        
        # Generate recommendation
        recommendation = self._generate_disease_recommendation(
            disease_data, urgency_level, age
        )
        
        return DiseaseMatch(
            disease_name=disease_data["name"],
            matching_symptoms=score_data["matched_symptoms"],
            confidence_score=round(adjusted_confidence, 2),
            urgency_level=urgency_level,
            recommendation=recommendation,
            sources=[]  # Will be populated by vector search
        )
    
    def _adjust_confidence_for_demographics(
        self,
        base_confidence: float,
        disease_id: str,
        age: Optional[int],
        duration_days: Optional[int]
    ) -> float:
        """Adjust confidence based on age and duration factors."""
        confidence = base_confidence
        
        # Age-based adjustments
        if age:
            if disease_id == "influenza" and (age < 5 or age > 65):
                confidence *= 1.2  # Higher risk groups
            elif disease_id == "migraine" and (age < 10 or age > 70):
                confidence *= 0.8  # Less common in these age groups
        
        # Duration-based adjustments
        if duration_days:
            if disease_id in ["dengue", "malaria"] and duration_days > 7:
                confidence *= 1.1  # Longer duration increases likelihood
            elif disease_id == "influenza" and duration_days > 10:
                confidence *= 0.7  # Flu typically resolves within a week
        
        return min(1.0, confidence)
    
    def _determine_disease_urgency(
        self,
        disease_id: str,
        symptoms: List[str],
        age: Optional[int],
        duration_days: Optional[int]
    ) -> str:
        """Determine urgency level for a specific disease."""
        disease_data = self.disease_db[disease_id]
        urgency_factors = disease_data.get("urgency_factors", [])
        
        # Check for disease-specific urgent symptoms
        has_urgent_symptoms = any(factor in " ".join(symptoms) for factor in urgency_factors)
        
        if has_urgent_symptoms:
            return "high"
        
        # Age-based urgency
        if age and (age < 5 or age > 65):
            if disease_id in ["influenza", "dengue", "malaria"]:
                return "medium"
        
        # Duration-based urgency
        if duration_days and duration_days > 7:
            if disease_id in ["dengue", "malaria", "typhoid"]:
                return "medium"
        
        return "low"
    
    def _generate_disease_recommendation(
        self,
        disease_data: Dict[str, Any],
        urgency_level: str,
        age: Optional[int]
    ) -> str:
        """Generate recommendation for a specific disease."""
        recommendations = disease_data.get("recommendations", [])
        base_rec = " ".join(recommendations[:2])  # First 2 recommendations
        
        if urgency_level == "high":
            return f"⚠️ Seek immediate medical attention. {base_rec}"
        elif urgency_level == "medium":
            return f"Consult a healthcare provider soon. {base_rec}"
        else:
            return base_rec
    
    def _assess_urgency(
        self,
        symptoms: List[str],
        age: Optional[int],
        duration_days: Optional[int],
        additional_info: Optional[str]
    ) -> Dict[str, Any]:
        """Assess overall urgency level of the symptoms."""
        emergency_keywords = self.urgency_rules["emergency"]["keywords"]
        urgent_keywords = self.urgency_rules["urgent"]["keywords"]
        
        # Check for emergency keywords
        all_text = " ".join(symptoms) + " " + (additional_info or "")
        
        for keyword in emergency_keywords:
            if keyword in all_text.lower():
                return {
                    "level": "emergency",
                    "message": self.urgency_rules["emergency"]["message"]
                }
        
        # Check for urgent keywords
        for keyword in urgent_keywords:
            if keyword in all_text.lower():
                return {
                    "level": "urgent",
                    "message": self.urgency_rules["urgent"]["message"]
                }
        
        # Age-based urgency
        if age and (age < 2 or age > 70) and len(symptoms) >= 2:
            return {
                "level": "urgent",
                "message": "Due to age, medical evaluation recommended"
            }
        
        # Duration and symptom count based
        if duration_days and duration_days >= 7 and len(symptoms) >= 3:
            return {
                "level": "medium",
                "message": self.urgency_rules["moderate"]["message"]
            }
        
        return {
            "level": "low",
            "message": self.urgency_rules["low"]["message"]
        }
    
    def _generate_general_advice(
        self,
        symptoms: List[str],
        urgency_assessment: Dict[str, Any],
        age: Optional[int]
    ) -> str:
        """Generate general health advice based on symptoms."""
        base_advice = [
            "Stay hydrated by drinking plenty of fluids",
            "Get adequate rest and sleep",
            "Monitor your symptoms closely"
        ]
        
        # Symptom-specific advice
        if "fever" in symptoms:
            base_advice.append("Take paracetamol for fever relief (follow dosing instructions)")
        
        if "cough" in symptoms:
            base_advice.append("Use honey or throat lozenges for cough relief")
        
        if "pain" in symptoms:
            base_advice.append("Apply heat or cold therapy as appropriate for pain relief")
        
        if "nausea" in symptoms or "diarrhea" in symptoms:
            base_advice.append("Eat light, bland foods and consider oral rehydration solutions")
        
        # Age-specific advice
        if age and age < 18:
            base_advice.append("Ensure parental supervision and consult pediatric guidance")
        
        # Urgency-based advice
        if urgency_assessment["level"] in ["urgent", "emergency"]:
            base_advice.insert(0, urgency_assessment["message"])
        
        return ". ".join(base_advice[:4]) + "."  # Limit to 4 pieces of advice
    
    def _should_seek_medical_attention(
        self,
        urgency_assessment: Dict[str, Any],
        symptom_count: int,
        duration_days: Optional[int]
    ) -> bool:
        """Determine if medical attention should be sought."""
        urgency_level = urgency_assessment["level"]
        
        if urgency_level in ["emergency", "urgent"]:
            return True
        
        if symptom_count >= 4:  # Many symptoms
            return True
        
        if duration_days and duration_days >= 7:  # Prolonged symptoms
            return True
        
        return False
    
    def get_disease_info(self, disease_name: str) -> Optional[Dict[str, Any]]:
        """Get detailed information about a specific disease."""
        for disease_id, disease_data in self.disease_db.items():
            if disease_data["name"].lower() == disease_name.lower():
                return disease_data
        return None
    
    def add_source_documents(
        self, 
        disease_matches: List[DiseaseMatch], 
        source_documents: List[SourceDocument]
    ) -> List[DiseaseMatch]:
        """Add source documents to disease matches based on relevance."""
        for match in disease_matches:
            # Find relevant sources for this disease
            relevant_sources = []
            for source in source_documents:
                if (match.disease_name.lower() in source.snippet.lower() or 
                    any(symptom in source.snippet.lower() for symptom in match.matching_symptoms)):
                    relevant_sources.append(source)
            
            match.sources = relevant_sources[:3]  # Top 3 relevant sources
        
        return disease_matches