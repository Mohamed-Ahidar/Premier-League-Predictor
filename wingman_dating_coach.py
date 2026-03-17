"""
💘 WINGMAN - AI Dating Coach 💘
L'assistant IA qui transforme ton game sur les apps de rencontre

Features:
- Analyse de profil et suggestions d'amélioration
- Générateur de messages d'ouverture personnalisés
- Suggestions de réponses intelligentes
- Détection d'intérêt de l'autre personne
- Rizz Score (évaluation de ton game en temps réel)
- Conseils contextuels pour maintenir la conversation

Ce prototype montre la base d'une app qui pourrait faire 3M€ ARR
"""

import json
from datetime import datetime
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import random


# ========================
# MODÈLES DE DONNÉES
# ========================

class InterestLevel(Enum):
    """Niveau d'intérêt détecté"""
    VERY_HIGH = "🔥 Très intéressé(e)"
    HIGH = "😊 Intéressé(e)"
    MEDIUM = "😐 Neutre"
    LOW = "😕 Peu intéressé(e)"
    VERY_LOW = "❌ Pas intéressé(e)"

class ConversationVibe(Enum):
    """Type de vibe de la conversation"""
    FLIRTY = "flirty"
    FUNNY = "funny"
    DEEP = "deep"
    CASUAL = "casual"
    PROFESSIONAL = "professional"

@dataclass
class DatingProfile:
    """Profil utilisateur sur app de rencontre"""
    name: str
    age: int
    bio: str
    photos_count: int
    interests: List[str]
    occupation: Optional[str] = None
    education: Optional[str] = None
    prompts: Optional[List[Dict[str, str]]] = None  # Questions/réponses Hinge-style

@dataclass
class Message:
    """Message dans une conversation"""
    sender: str  # "user" ou "match"
    content: str
    timestamp: datetime
    
@dataclass
class Conversation:
    """Conversation complète avec un match"""
    match_name: str
    match_profile: DatingProfile
    messages: List[Message]
    started_at: datetime
    
@dataclass
class ProfileAnalysis:
    """Analyse d'un profil dating"""
    overall_score: float  # 0-100
    strengths: List[str]
    weaknesses: List[str]
    photo_score: float
    bio_score: float
    prompt_score: float
    suggestions: List[str]
    estimated_match_rate: str

@dataclass
class MessageSuggestion:
    """Suggestion de réponse par l'IA"""
    message: str
    vibe: ConversationVibe
    reasoning: str
    success_probability: float
    rizz_score: float  # 0-10

@dataclass
class ConversationInsights:
    """Analyse de conversation"""
    interest_level: InterestLevel
    conversation_health: float  # 0-100
    red_flags: List[str]
    green_flags: List[str]
    next_move_suggestion: str
    should_ask_out: bool
    estimated_response_time: str


# ========================
# MOTEUR IA - CŒUR DE L'APP
# ========================

class WingmanAI:
    """
    Intelligence artificielle qui analyse et optimise tes conversations dating
    
    En production, utiliserait:
    - GPT-4/Claude pour la génération de messages
    - Modèle ML entraîné sur millions de conversations dating
    - NLP pour analyse de sentiment et détection d'intérêt
    """
    
    def __init__(self):
        self.personality_types = {
            "playful": {"emoji_use": "high", "humor": "high", "questions": "medium"},
            "genuine": {"emoji_use": "medium", "humor": "medium", "questions": "high"},
            "confident": {"emoji_use": "low", "humor": "medium", "questions": "low"},
            "romantic": {"emoji_use": "high", "humor": "low", "questions": "high"}
        }
        
    # ========================
    # ANALYSE DE PROFIL
    # ========================
    
    def analyze_profile(self, profile: DatingProfile) -> ProfileAnalysis:
        """
        Analyse un profil dating et donne des suggestions d'amélioration
        Feature #1 : Profile Optimizer
        """
        
        # Analyse des photos
        photo_score = self._analyze_photos(profile.photos_count)
        
        # Analyse de la bio
        bio_score = self._analyze_bio(profile.bio)
        
        # Analyse des prompts (questions Hinge-style)
        prompt_score = self._analyze_prompts(profile.prompts) if profile.prompts else 50.0
        
        # Score global
        overall_score = (photo_score * 0.4 + bio_score * 0.35 + prompt_score * 0.25)
        
        # Identifier forces et faiblesses
        strengths = []
        weaknesses = []
        suggestions = []
        
        # Photos
        if photo_score >= 80:
            strengths.append("Excellent choix de photos - varié et authentique")
        elif photo_score >= 60:
            strengths.append("Photos correctes")
        else:
            weaknesses.append("Pas assez de photos ou qualité insuffisante")
            suggestions.append(f"Ajoute {6 - profile.photos_count} photos de plus - vise 6 photos minimum")
            suggestions.append("Inclus au moins: 1 photo visage claire, 1 en activité, 1 avec amis, 1 qui montre ton style")
        
        # Bio
        bio_length = len(profile.bio.split())
        if bio_score >= 80:
            strengths.append("Bio engageante et intéressante")
        elif bio_score >= 60:
            if bio_length < 15:
                weaknesses.append("Bio trop courte")
                suggestions.append("Développe ta bio - ajoute tes passions, ce qui te rend unique")
            else:
                weaknesses.append("Bio manque de personnalité")
                suggestions.append("Ajoute de l'humour ou un hook accrocheur dans ta bio")
        else:
            weaknesses.append("Bio inefficace ou inexistante")
            suggestions.append("Réécris ta bio: commence par un hook, mentionne 2-3 passions, termine par un call-to-action")
        
        # Centres d'intérêt
        if len(profile.interests) < 3:
            weaknesses.append("Pas assez de centres d'intérêt mentionnés")
            suggestions.append("Ajoute plus d'intérêts - ça donne des conversation starters")
        else:
            strengths.append(f"{len(profile.interests)} centres d'intérêt - bon potentiel de connexion")
        
        # Prompts
        if profile.prompts:
            if prompt_score >= 80:
                strengths.append("Excellentes réponses aux prompts - originales et engageantes")
            elif prompt_score >= 60:
                suggestions.append("Améliore tes réponses aux prompts - sois plus spécifique et ajoute de l'humour")
            else:
                weaknesses.append("Réponses aux prompts génériques")
                suggestions.append("Réécris tes prompts: évite les clichés, sois spécifique, raconte une micro-histoire")
        
        # Estimation du taux de match
        if overall_score >= 80:
            match_rate = "Élevé (15-25% de likes → match)"
        elif overall_score >= 65:
            match_rate = "Moyen-Élevé (10-15% de likes → match)"
        elif overall_score >= 50:
            match_rate = "Moyen (5-10% de likes → match)"
        else:
            match_rate = "Faible (<5% de likes → match)"
        
        return ProfileAnalysis(
            overall_score=round(overall_score, 1),
            strengths=strengths,
            weaknesses=weaknesses,
            photo_score=round(photo_score, 1),
            bio_score=round(bio_score, 1),
            prompt_score=round(prompt_score, 1),
            suggestions=suggestions,
            estimated_match_rate=match_rate
        )
    
    def _analyze_photos(self, count: int) -> float:
        """Score les photos (simplifié - en prod: computer vision)"""
        if count >= 6:
            return 90.0
        elif count >= 4:
            return 75.0
        elif count >= 2:
            return 55.0
        else:
            return 30.0
    
    def _analyze_bio(self, bio: str) -> float:
        """Analyse la qualité de la bio"""
        if not bio or len(bio) < 10:
            return 20.0
        
        score = 50.0
        words = bio.split()
        
        # Longueur optimale: 20-50 mots
        if 20 <= len(words) <= 50:
            score += 20
        elif len(words) < 20:
            score += 10
        
        # Présence d'emojis (modération)
        emoji_count = sum(1 for char in bio if char in '😀😁😂🤣😃😄😅😆😉😊🔥💪❤️🎉✨🌟')
        if 1 <= emoji_count <= 3:
            score += 10
        
        # Mots positifs/intéressants
        positive_words = ['passionné', 'adore', 'voyage', 'aventure', 'créatif', 'curieux', 
                         'foodie', 'sport', 'musique', 'cinéma', 'lecture', 'humour']
        if any(word in bio.lower() for word in positive_words):
            score += 15
        
        # Évite les clichés
        cliches = ['fluent in sarcasm', 'love to laugh', 'work hard play hard', 
                  'looking for adventure', 'netflix', 'wine', 'gym']
        if any(cliche in bio.lower() for cliche in cliches):
            score -= 10
        
        return min(100.0, max(0.0, score))
    
    def _analyze_prompts(self, prompts: List[Dict]) -> float:
        """Analyse les réponses aux prompts"""
        if not prompts:
            return 50.0
        
        scores = []
        for prompt in prompts:
            answer = prompt.get('answer', '')
            if len(answer) > 50:  # Réponse détaillée
                scores.append(80)
            elif len(answer) > 20:  # Réponse moyenne
                scores.append(60)
            else:  # Réponse courte
                scores.append(40)
        
        return sum(scores) / len(scores) if scores else 50.0
    
    # ========================
    # GÉNÉRATEUR D'OPENERS
    # ========================
    
    def generate_openers(self, match_profile: DatingProfile, user_style: str = "genuine") -> List[MessageSuggestion]:
        """
        Génère des messages d'ouverture personnalisés
        Feature #2: Smart Opener Generator
        
        En prod: utiliserait GPT-4/Claude avec le profil complet
        """
        
        openers = []
        
        # Opener basé sur un centre d'intérêt commun
        if match_profile.interests:
            interest = random.choice(match_profile.interests)
            openers.append(MessageSuggestion(
                message=f"Hey {match_profile.name}! J'ai vu que tu aimes {interest} - moi aussi! Tu as des recommandations à partager? 😊",
                vibe=ConversationVibe.CASUAL,
                reasoning=f"Connexion sur intérêt commun ({interest}) - taux de réponse élevé",
                success_probability=0.75,
                rizz_score=7.5
            ))
        
        # Opener basé sur la bio
        if match_profile.bio and len(match_profile.bio) > 20:
            # Extraire un élément de la bio (simplifié)
            bio_words = match_profile.bio.split()
            if len(bio_words) > 5:
                openers.append(MessageSuggestion(
                    message=f"'{match_profile.bio[:50]}...' - OK maintenant tu dois me raconter l'histoire complète! 😄",
                    vibe=ConversationVibe.FUNNY,
                    reasoning="Référence directe à sa bio - montre que tu as lu son profil",
                    success_probability=0.68,
                    rizz_score=8.0
                ))
        
        # Opener question originale
        openers.append(MessageSuggestion(
            message=f"Question rapide {match_profile.name}: si tu pouvais avoir un super-pouvoir pour 24h, ce serait quoi? 🦸‍♀️",
            vibe=ConversationVibe.FUNNY,
            reasoning="Question originale et ludique - encourage une réponse détaillée",
            success_probability=0.72,
            rizz_score=7.8
        ))
        
        # Opener compliment + question
        openers.append(MessageSuggestion(
            message=f"Hey {match_profile.name}, ton profil dégage une énergie super positive! Dis-moi, c'est quoi ton spot préféré en ville? ✨",
            vibe=ConversationVibe.DEEP,
            reasoning="Compliment authentique + question locale - crée connexion immédiate",
            success_probability=0.80,
            rizz_score=8.5
        ))
        
        # Opener humoristique
        openers.append(MessageSuggestion(
            message=f"Scénario: on est en apocalypse zombie, je te croise, tu me fais confiance ou pas? 🧟‍♂️ (question importante pour savoir si on match)",
            vibe=ConversationVibe.FUNNY,
            reasoning="Humour + scénario imaginaire - différenciation forte",
            success_probability=0.65,
            rizz_score=9.0
        ))
        
        # Trier par rizz score
        openers.sort(key=lambda x: x.rizz_score, reverse=True)
        
        return openers[:4]  # Top 4 suggestions
    
    # ========================
    # SUGGESTIONS DE RÉPONSES
    # ========================
    
    def suggest_replies(self, conversation: Conversation, user_style: str = "genuine") -> List[MessageSuggestion]:
        """
        Suggère des réponses intelligentes basées sur le contexte
        Feature #3: Reply Suggestions (LA KILLER FEATURE)
        
        En prod: analyse complète avec LLM du contexte + personnalité
        """
        
        if not conversation.messages:
            return []
        
        last_message = conversation.messages[-1]
        
        # Ne suggère que si c'est l'autre personne qui a parlé en dernier
        if last_message.sender == "user":
            return []
        
        suggestions = []
        message_lower = last_message.content.lower()
        
        # Détection de question
        if "?" in last_message.content:
            # C'est une question - il faut répondre puis rebondir
            suggestions.append(MessageSuggestion(
                message=self._generate_answer_with_bounce(last_message.content, conversation),
                vibe=ConversationVibe.DEEP,
                reasoning="Répond à sa question puis relance la conversation",
                success_probability=0.85,
                rizz_score=8.0
            ))
        
        # Détection de message court (type "lol", "haha", etc.)
        if len(last_message.content.split()) <= 3 and any(word in message_lower for word in ['lol', 'haha', 'mdr', '😂', '😄']):
            suggestions.append(MessageSuggestion(
                message="Bon clairement j'ai trouvé ton point faible niveau humour 😄 Du coup, raconte-moi un truc random sur toi que personne ne sait?",
                vibe=ConversationVibe.FUNNY,
                reasoning="Message court = relance nécessaire avec nouvelle direction",
                success_probability=0.70,
                rizz_score=7.5
            ))
        
        # Détection d'intérêt partagé mentionné
        if any(interest.lower() in message_lower for interest in conversation.match_profile.interests):
            suggestions.append(MessageSuggestion(
                message=f"No way! On a vraiment les mêmes goûts alors 😊 Faut qu'on se fasse ça ensemble un de ces jours",
                vibe=ConversationVibe.FLIRTY,
                reasoning="Capitalise sur intérêt commun + subtle escalation",
                success_probability=0.78,
                rizz_score=8.5
            ))
        
        # Suggestion de transition vers date
        if len(conversation.messages) >= 10:  # Conversation bien engagée
            suggestions.append(MessageSuggestion(
                message=f"Bon {conversation.match_name}, j'avoue que cette conversation est vraiment cool mais je préfère continuer ça autour d'un café IRL. T'es dispo cette semaine? ☕",
                vibe=ConversationVibe.CASUAL,
                reasoning="Conversation suffisamment avancée pour proposer une date",
                success_probability=0.65,
                rizz_score=9.0
            ))
        
        # Réponse générique engageante
        suggestions.append(MessageSuggestion(
            message="Intéressant! Et du coup ça te plaît? Raconte-moi plus 😊",
            vibe=ConversationVibe.CASUAL,
            reasoning="Réponse sûre qui maintient la conversation",
            success_probability=0.75,
            rizz_score=6.5
        ))
        
        # Trier par rizz score
        suggestions.sort(key=lambda x: x.rizz_score, reverse=True)
        
        return suggestions[:3]  # Top 3 suggestions
    
    def _generate_answer_with_bounce(self, question: str, conversation: Conversation) -> str:
        """Génère une réponse qui répond + relance (simplifié)"""
        # En prod: vrai LLM qui comprend et répond contextuellement
        
        answers = [
            f"Ahah bonne question! Moi je dirais [réponse personnalisée]. Et toi, {conversation.match_name}?",
            f"Hmm j'hésite entre plusieurs réponses 🤔 Mais je pense que [réponse]. C'est quoi ton avis là-dessus?",
            f"Franchement j'avoue que [réponse engageante]. Mais maintenant c'est moi qui pose les questions - toi tu ferais quoi? 😄"
        ]
        
        return random.choice(answers)
    
    # ========================
    # ANALYSE DE CONVERSATION
    # ========================
    
    def analyze_conversation(self, conversation: Conversation) -> ConversationInsights:
        """
        Analyse l'état de la conversation et détecte l'intérêt
        Feature #4: Interest Level Detector
        
        En prod: ML model entraîné sur millions de conversations
        """
        
        if not conversation.messages:
            return ConversationInsights(
                interest_level=InterestLevel.MEDIUM,
                conversation_health=50.0,
                red_flags=[],
                green_flags=[],
                next_move_suggestion="Envoie un opener engageant!",
                should_ask_out=False,
                estimated_response_time="N/A"
            )
        
        # Calculer les métriques
        match_messages = [m for m in conversation.messages if m.sender == "match"]
        user_messages = [m for m in conversation.messages if m.sender == "user"]
        
        # Ratio de messages (idéalement proche de 1:1)
        message_ratio = len(match_messages) / len(user_messages) if user_messages else 0
        
        # Longueur moyenne des messages du match
        avg_match_length = sum(len(m.content.split()) for m in match_messages) / len(match_messages) if match_messages else 0
        
        # Temps de réponse (simulé)
        if len(match_messages) >= 2:
            response_times = []
            for i in range(1, len(match_messages)):
                # Trouver le message user précédent
                user_before = [m for m in user_messages if m.timestamp < match_messages[i].timestamp]
                if user_before:
                    time_diff = (match_messages[i].timestamp - user_before[-1].timestamp).total_seconds() / 60
                    response_times.append(time_diff)
            
            avg_response_time = sum(response_times) / len(response_times) if response_times else 60
        else:
            avg_response_time = 60
        
        # Présence d'emojis dans messages du match
        emoji_count = sum(1 for m in match_messages for char in m.content if char in '😀😁😂🤣😃😄😅😆😉😊🔥💪❤️🎉✨🌟')
        emoji_ratio = emoji_count / len(match_messages) if match_messages else 0
        
        # Questions posées par le match
        questions_from_match = sum(1 for m in match_messages if '?' in m.content)
        
        # Green flags
        green_flags = []
        if message_ratio >= 0.8:
            green_flags.append("✅ Elle répond régulièrement - bon engagement")
        if avg_match_length > 15:
            green_flags.append("✅ Messages détaillés - elle investit dans la conversation")
        if avg_response_time < 30:
            green_flags.append("✅ Répond rapidement - signe d'intérêt fort")
        if emoji_ratio > 1.0:
            green_flags.append("✅ Utilise beaucoup d'emojis - conversation positive")
        if questions_from_match >= 2:
            green_flags.append("✅ Pose des questions - veut te connaître")
        
        # Red flags
        red_flags = []
        if message_ratio < 0.5:
            red_flags.append("⚠️ Elle répond peu - intérêt faible")
        if avg_match_length < 8:
            red_flags.append("⚠️ Messages très courts - pas vraiment engagée")
        if avg_response_time > 120:
            red_flags.append("⚠️ Répond très lentement - priorité faible")
        if emoji_ratio == 0 and len(match_messages) > 3:
            red_flags.append("⚠️ Aucun emoji - ton distant")
        if questions_from_match == 0 and len(match_messages) > 5:
            red_flags.append("⚠️ Ne pose aucune question - pas curieuse")
        
        # Déterminer le niveau d'intérêt
        interest_score = 0
        interest_score += min(message_ratio * 30, 30)
        interest_score += min(avg_match_length / 20 * 20, 20)
        interest_score += max(0, 20 - (avg_response_time / 10))
        interest_score += min(emoji_ratio * 10, 15)
        interest_score += questions_from_match * 5
        
        if interest_score >= 75:
            interest_level = InterestLevel.VERY_HIGH
        elif interest_score >= 60:
            interest_level = InterestLevel.HIGH
        elif interest_score >= 40:
            interest_level = InterestLevel.MEDIUM
        elif interest_score >= 25:
            interest_level = InterestLevel.LOW
        else:
            interest_level = InterestLevel.VERY_LOW
        
        # Santé de la conversation
        conversation_health = interest_score
        
        # Suggestion de prochaine action
        if len(conversation.messages) >= 15 and interest_level in [InterestLevel.VERY_HIGH, InterestLevel.HIGH]:
            next_move = "🎯 C'est le moment parfait pour proposer une date!"
            should_ask_out = True
        elif interest_level == InterestLevel.VERY_LOW:
            next_move = "😕 Conversation difficile - essaie un nouveau sujet ou passe à un autre match"
            should_ask_out = False
        elif message_ratio < 1.0:
            next_move = "💬 Pose-lui une question pour relancer - elle attend que tu mènes"
            should_ask_out = False
        else:
            next_move = "✨ Continue comme ça, ça se passe bien!"
            should_ask_out = False
        
        # Estimation temps de réponse
        if avg_response_time < 15:
            response_time_est = "Très rapide (<15 min)"
        elif avg_response_time < 60:
            response_time_est = "Rapide (15-60 min)"
        elif avg_response_time < 180:
            response_time_est = "Moyen (1-3h)"
        else:
            response_time_est = "Lent (>3h)"
        
        return ConversationInsights(
            interest_level=interest_level,
            conversation_health=round(conversation_health, 1),
            red_flags=red_flags,
            green_flags=green_flags,
            next_move_suggestion=next_move,
            should_ask_out=should_ask_out,
            estimated_response_time=response_time_est
        )
    
    # ========================
    # RIZZ SCORE CALCULATOR
    # ========================
    
    def calculate_rizz_score(self, message: str) -> Tuple[float, str]:
        """
        Calcule le Rizz Score d'un message (0-10)
        Feature #5: Real-time Rizz Score
        
        Analyse: humour, confiance, originalité, timing
        """
        
        score = 5.0  # Base score
        feedback = []
        
        # Longueur optimale
        word_count = len(message.split())
        if 8 <= word_count <= 25:
            score += 1.0
            feedback.append("✓ Longueur parfaite")
        elif word_count < 8:
            score -= 0.5
            feedback.append("Trop court - développe un peu plus")
        else:
            score -= 0.3
            feedback.append("Un peu long - sois plus concis")
        
        # Présence de question
        if '?' in message:
            score += 1.0
            feedback.append("✓ Question = engagement")
        
        # Emojis (modération)
        emoji_count = sum(1 for char in message if char in '😀😁😂🤣😃😄😅😆😉😊🔥💪❤️🎉✨🌟')
        if 1 <= emoji_count <= 2:
            score += 0.5
            feedback.append("✓ Bon usage d'emojis")
        elif emoji_count > 3:
            score -= 1.0
            feedback.append("⚠️ Trop d'emojis")
        
        # Mots de confiance
        confident_words = ['clairement', 'franchement', 'avoue', 'challenge', 'faut qu']
        if any(word in message.lower() for word in confident_words):
            score += 0.8
            feedback.append("✓ Ton confiant")
        
        # Humour/playfulness
        playful_indicators = ['haha', 'lol', 'mdr', '😂', '😄', 'ahah', 'genre']
        if any(indicator in message.lower() for indicator in playful_indicators):
            score += 0.7
            feedback.append("✓ Ton léger et fun")
        
        # Éviter le try-hard
        tryhard_indicators = ['belle', 'magnifique', 'princesse', 'ange', 'bébé']
        if any(word in message.lower() for word in tryhard_indicators):
            score -= 2.0
            feedback.append("❌ Évite les compliments too much")
        
        # Messages trop génériques
        generic_phrases = ['comment ça va', 'tu fais quoi', 'salut ça va']
        if any(phrase in message.lower() for phrase in generic_phrases):
            score -= 1.5
            feedback.append("⚠️ Trop générique - sois plus original")
        
        # Capitaliser correctement
        if message.isupper():
            score -= 1.0
            feedback.append("❌ Pas de CAPS LOCK")
        
        score = max(0.0, min(10.0, score))
        
        if score >= 8.5:
            overall = "🔥 ELITE RIZZ"
        elif score >= 7.0:
            overall = "😎 SOLID GAME"
        elif score >= 5.5:
            overall = "👍 CORRECT"
        elif score >= 4.0:
            overall = "😬 PEUT MIEUX FAIRE"
        else:
            overall = "💀 RED FLAG"
        
        feedback_text = f"{overall}\n" + "\n".join(f"  • {f}" for f in feedback)
        
        return round(score, 1), feedback_text


# ========================
# DÉMONSTRATION COMPLÈTE
# ========================

def demo():
    """Démo complète de Wingman AI Dating Coach"""
    
    print("=" * 80)
    print("💘 WINGMAN - AI DATING COACH 💘")
    print("Ton assistant IA pour cartonner sur les apps de rencontre")
    print("=" * 80)
    print()
    
    # Initialiser Wingman
    wingman = WingmanAI()
    
    # ==================
    # DEMO 1: ANALYSE DE PROFIL
    # ==================
    print("\n" + "=" * 80)
    print("📊 FEATURE #1: ANALYSE DE PROFIL")
    print("=" * 80)
    
    user_profile = DatingProfile(
        name="Lucas",
        age=23,
        bio="Étudiant ingénieur passionné de sport et de voyages 🌍",
        photos_count=3,
        interests=["Voyages", "Sport", "Cinéma", "Cuisine"],
        occupation="Étudiant à l'ENSEEIHT",
        prompts=[
            {"question": "Mon talent caché", "answer": "Je fais d'excellentes crêpes"},
            {"question": "Je suis bizarre parce que", "answer": "J'écoute la même chanson en boucle pendant des jours"}
        ]
    )
    
    analysis = wingman.analyze_profile(user_profile)
    
    print(f"\n🎯 SCORE GLOBAL: {analysis.overall_score}/100")
    print(f"📸 Photos: {analysis.photo_score}/100")
    print(f"📝 Bio: {analysis.bio_score}/100")
    print(f"💬 Prompts: {analysis.prompt_score}/100")
    print(f"📊 Taux de match estimé: {analysis.estimated_match_rate}")
    
    print(f"\n💪 POINTS FORTS:")
    for strength in analysis.strengths:
        print(f"  ✅ {strength}")
    
    print(f"\n⚠️ POINTS FAIBLES:")
    for weakness in analysis.weaknesses:
        print(f"  ❌ {weakness}")
    
    print(f"\n💡 SUGGESTIONS D'AMÉLIORATION:")
    for i, suggestion in enumerate(analysis.suggestions, 1):
        print(f"  {i}. {suggestion}")
    
    # ==================
    # DEMO 2: GÉNÉRATEUR D'OPENERS
    # ==================
    print("\n" + "=" * 80)
    print("💬 FEATURE #2: GÉNÉRATEUR D'OPENERS PERSONNALISÉS")
    print("=" * 80)
    
    match_profile = DatingProfile(
        name="Emma",
        age=24,
        bio="Photographe et amoureuse de café ☕📸 Toujours partante pour découvrir de nouveaux spots en ville!",
        photos_count=6,
        interests=["Photographie", "Café", "Voyages", "Art"],
        occupation="Photographe freelance"
    )
    
    print(f"\n🎯 Nouveau match: {match_profile.name}, {match_profile.age} ans")
    print(f"📝 Bio: \"{match_profile.bio}\"")
    print(f"❤️ Intérêts: {', '.join(match_profile.interests)}")
    
    openers = wingman.generate_openers(match_profile)
    
    print(f"\n💌 TOP 4 MESSAGES D'OUVERTURE:")
    for i, opener in enumerate(openers, 1):
        print(f"\n{i}. [{opener.vibe.value.upper()}] - Rizz Score: {opener.rizz_score}/10")
        print(f"   📱 \"{opener.message}\"")
        print(f"   💭 Pourquoi: {opener.reasoning}")
        print(f"   📈 Probabilité de réponse: {opener.success_probability*100:.0f}%")
    
    # ==================
    # DEMO 3: CONVERSATION + SUGGESTIONS
    # ==================
    print("\n" + "=" * 80)
    print("💬 FEATURE #3: SUGGESTIONS DE RÉPONSES INTELLIGENTES")
    print("=" * 80)
    
    # Simuler une conversation
    conversation = Conversation(
        match_name="Emma",
        match_profile=match_profile,
        messages=[
            Message("user", "Hey Emma! J'ai vu que tu aimes la photo - moi aussi! Tu shoot surtout quoi comme style? 😊", datetime.now()),
            Message("match", "Hey! Ah cool 😄 Moi je fais surtout du portrait et un peu de street photo. Toi?", datetime.now()),
            Message("user", "Pareil! Le street surtout. T'as un spot préféré en ville?", datetime.now()),
            Message("match", "Ouais j'adore le quartier Saint-Cyprien le matin, la lumière est dingue! T'y vas des fois?", datetime.now()),
        ],
        started_at=datetime.now()
    )
    
    print("\n📱 CONVERSATION EN COURS:")
    for msg in conversation.messages[-4:]:
        sender_emoji = "👤" if msg.sender == "user" else "💝"
        sender_name = "Toi" if msg.sender == "user" else match_profile.name
        print(f"{sender_emoji} {sender_name}: {msg.content}")
    
    print("\n🤖 WINGMAN SUGGÈRE:")
    suggestions = wingman.suggest_replies(conversation)
    
    for i, suggestion in enumerate(suggestions, 1):
        print(f"\n{i}. [{suggestion.vibe.value.upper()}] - Rizz Score: {suggestion.rizz_score}/10")
        print(f"   📱 \"{suggestion.message}\"")
        print(f"   💭 {suggestion.reasoning}")
        print(f"   📈 Chance de succès: {suggestion.success_probability*100:.0f}%")
    
    # ==================
    # DEMO 4: ANALYSE DE CONVERSATION
    # ==================
    print("\n" + "=" * 80)
    print("📊 FEATURE #4: ANALYSE DE CONVERSATION & DÉTECTION D'INTÉRÊT")
    print("=" * 80)
    
    insights = wingman.analyze_conversation(conversation)
    
    print(f"\n🔥 NIVEAU D'INTÉRÊT: {insights.interest_level.value}")
    print(f"💯 SANTÉ DE LA CONVERSATION: {insights.conversation_health}/100")
    print(f"⏱️ Temps de réponse moyen: {insights.estimated_response_time}")
    
    if insights.green_flags:
        print(f"\n✅ GREEN FLAGS:")
        for flag in insights.green_flags:
            print(f"   {flag}")
    
    if insights.red_flags:
        print(f"\n⚠️ RED FLAGS:")
        for flag in insights.red_flags:
            print(f"   {flag}")
    
    print(f"\n🎯 PROCHAINE ACTION:")
    print(f"   {insights.next_move_suggestion}")
    
    if insights.should_ask_out:
        print(f"\n💘 RECOMMANDATION: Propose-lui une date maintenant!")
    
    # ==================
    # DEMO 5: RIZZ SCORE
    # ==================
    print("\n" + "=" * 80)
    print("🔥 FEATURE #5: RIZZ SCORE CALCULATOR")
    print("=" * 80)
    
    test_messages = [
        "Salut ça va?",
        "Hey Emma! J'adore ton vibe, on devrait se faire un café cette semaine? ☕",
        "WAAAW T'ES TROP BELLE MA PRINCESSE ❤️❤️❤️",
        "Ahah clairement tu as raison 😄 Bon challenge: prouve-moi que tu fais les meilleures crêpes de Toulouse!",
        "...",
    ]
    
    print("\n🎮 TEST DE DIFFÉRENTS MESSAGES:\n")
    for i, message in enumerate(test_messages, 1):
        print(f"{i}. Message: \"{message}\"")
        score, feedback = wingman.calculate_rizz_score(message)
        print(f"   Score: {score}/10")
        print(f"   {feedback}")
        print()
    
    # ==================
    # BUSINESS MODEL
    # ==================
    print("=" * 80)
    print("💰 BUSINESS MODEL - WINGMAN")
    print("=" * 80)
    
    print("""
📱 MODÈLE FREEMIUM:

FREE:
  • 5 suggestions de réponses par jour
  • 1 analyse de profil par semaine
  • Accès aux openers basiques

PREMIUM (9.99€/mois):
  • Suggestions illimitées
  • Analyses approfondies en temps réel
  • Accès aux meilleurs openers
  • Rizz Score en temps réel
  • Détection d'intérêt avancée
  • Coaching personnalisé

PRO (19.99€/mois):
  • Tout Premium +
  • Ghostwriting de conversations complètes
  • Optimisation de photos avec IA
  • Statistiques détaillées
  • Support prioritaire

📊 PROJECTIONS:
  • Mois 1-3: MVP + 1,000 beta users (bouche à oreille)
  • Mois 4-6: Lancement marketing → 50,000 users
  • Mois 7-12: Viralité TikTok → 500,000 users
  
  Avec 500k users et 5% conversion Premium:
  • 25,000 × 9.99€ = 250k€ MRR
  • = 3M€ ARR
  • Valorisation estimée (15x): 45M€
  
  Si tu gardes 40% après levées: 18M€ 💰

🎯 STRATÉGIE DE CROISSANCE:
  1. Launch sur ProductHunt
  2. Partenariat avec dating coaches sur TikTok/IG
  3. Témoignages viraux: "J'ai eu 10 dates ce mois-ci grâce à Wingman"
  4. Challenges sur réseaux: #WingmanChallenge
  5. Referral program: invite un pote → 1 mois gratuit

🔥 POURQUOI ÇA VA CARTONNER:
  • Pain point MASSIF: tout le monde galère sur les apps
  • Résultat immédiat et mesurable (plus de matchs/dates)
  • Viral par nature (succès = recommandation)
  • Sticky (utilisation quotidienne)
  • Market énorme (50M+ users dating apps en Europe)

🚀 NEXT STEPS POUR TOI:
  1. Créer un MVP avec ce code comme base
  2. Intégrer vraie API Claude pour les suggestions
  3. Développer une app mobile (React Native)
  4. Tester avec 50 amis beta
  5. Lancer sur ton campus (ENSEEIHT)
  6. Scale avec marketing TikTok

💡 Ce prototype contient les 5 features principales.
   En 3-6 mois tu peux avoir une vraie app sur l'App Store!
""")
    
    print("=" * 80)
    print("🎓 PARCOURS ENSEEIHT RECOMMANDÉ:")
    print("   → HPC et Big Data (pour les algos ML)")
    print("   → Ou Image et multimédia (pour photo optimization)")
    print("=" * 80)


if __name__ == "__main__":
    demo()
