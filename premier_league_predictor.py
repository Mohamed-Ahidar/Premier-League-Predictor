"""
PREMIER LEAGUE MATCH PREDICTOR
"""

import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import random
import json


# MODÈLES DE DONNÉES

class MatchResult(Enum):
    HOME_WIN = "home_win"
    DRAW = "draw"
    AWAY_WIN = "away_win"

@dataclass
class Team:
    """Représente une équipe de Premier League"""
    name: str
    # Stats globales
    overall_rating: float  # 0-100
    attack_rating: float   # 0-100
    defense_rating: float  # 0-100
    midfield_rating: float # 0-100
    
    # Stats spécifiques
    home_performance: float  # multiplicateur home advantage
    away_performance: float  # multiplicateur away
    
    # Forme récente
    recent_form: List[int]  # derniers 5 matchs: 3=win, 1=draw, 0=loss
    goals_scored_last5: int
    goals_conceded_last5: int
    
    # Stats de la saison
    matches_played: int
    wins: int
    draws: int
    losses: int
    goals_for: int
    goals_against: int
    
    # Facteurs additionnels
    injury_impact: float  # 0-1, 1=aucune blessure, 0=nombreuses blessures clés
    momentum: float  # 0-1, basé sur résultats récents
    
    def get_points(self) -> int:
        """Calcule des points actuels"""
        return self.wins * 3 + self.draws
    
    def get_form_score(self) -> float:
        """Score de forme récente (0-15, moyenne sur 5 matchs)"""
        return sum(self.recent_form)
    
    def get_goal_difference(self) -> int:
        """Différence de buts"""
        return self.goals_for - self.goals_against

@dataclass
class Match:
    """Représente un match"""
    home_team: Team
    away_team: Team
    date: datetime
    venue: str

@dataclass
class Prediction:
    """Prédiction d'un match"""
    match: Match
    home_win_probability: float
    draw_probability: float
    away_win_probability: float
    predicted_result: MatchResult
    predicted_score: Tuple[int, int]
    confidence: float
    key_factors: Dict[str, float]


# DATASET - ÉQUIPES PREMIER LEAGUE 2024/25

def create_premier_league_teams() -> Dict[str, Team]:
    """Crée les équipes de Premier League avec des stats réalistes
    Basé sur les performances réelles de la saison 2024/25"""
    teams = {
        "Manchester City": Team(
            name="Manchester City",
            overall_rating=92,
            attack_rating=95,
            defense_rating=88,
            midfield_rating=93,
            home_performance=1.15,
            away_performance=1.10,
            recent_form=[3, 3, 3, 1, 3],  # WWWDW
            goals_scored_last5=12,
            goals_conceded_last5=3,
            matches_played=23,
            wins=15,
            draws=5,
            losses=3,
            goals_for=52,
            goals_against=28,
            injury_impact=0.85,
            momentum=0.85
        ),
        "Liverpool": Team(
            name="Liverpool",
            overall_rating=91,
            attack_rating=93,
            defense_rating=87,
            midfield_rating=90,
            home_performance=1.18,
            away_performance=1.08,
            recent_form=[3, 3, 3, 3, 1],  # WWWWD
            goals_scored_last5=14,
            goals_conceded_last5=4,
            matches_played=22,
            wins=16,
            draws=4,
            losses=2,
            goals_for=54,
            goals_against=24,
            injury_impact=0.90,
            momentum=0.90
        ),
        "Arsenal": Team(
            name="Arsenal",
            overall_rating=89,
            attack_rating=90,
            defense_rating=86,
            midfield_rating=88,
            home_performance=1.16,
            away_performance=1.05,
            recent_form=[3, 1, 3, 3, 3],  # WDWWW
            goals_scored_last5=11,
            goals_conceded_last5=4,
            matches_played=23,
            wins=14,
            draws=6,
            losses=3,
            goals_for=48,
            goals_against=26,
            injury_impact=0.80,
            momentum=0.82
        ),
        "Chelsea": Team(
            name="Chelsea",
            overall_rating=85,
            attack_rating=87,
            defense_rating=82,
            midfield_rating=85,
            home_performance=1.12,
            away_performance=1.02,
            recent_form=[3, 3, 1, 0, 3],  # WWDLW
            goals_scored_last5=10,
            goals_conceded_last5=6,
            matches_played=23,
            wins=12,
            draws=6,
            losses=5,
            goals_for=45,
            goals_against=32,
            injury_impact=0.75,
            momentum=0.70
        ),
        "Manchester United": Team(
            name="Manchester United",
            overall_rating=83,
            attack_rating=84,
            defense_rating=80,
            midfield_rating=82,
            home_performance=1.10,
            away_performance=0.95,
            recent_form=[1, 0, 3, 1, 3],  # DLWDW
            goals_scored_last5=8,
            goals_conceded_last5=7,
            matches_played=23,
            wins=10,
            draws=7,
            losses=6,
            goals_for=38,
            goals_against=35,
            injury_impact=0.70,
            momentum=0.65
        ),
        "Newcastle": Team(
            name="Newcastle",
            overall_rating=84,
            attack_rating=85,
            defense_rating=83,
            midfield_rating=83,
            home_performance=1.14,
            away_performance=1.00,
            recent_form=[3, 3, 0, 3, 1],  # WWLWD
            goals_scored_last5=10,
            goals_conceded_last5=5,
            matches_played=23,
            wins=11,
            draws=7,
            losses=5,
            goals_for=42,
            goals_against=30,
            injury_impact=0.82,
            momentum=0.75
        ),
        "Tottenham": Team(
            name="Tottenham",
            overall_rating=82,
            attack_rating=88,
            defense_rating=75,
            midfield_rating=82,
            home_performance=1.13,
            away_performance=0.98,
            recent_form=[3, 0, 3, 1, 0],  # WLWDL
            goals_scored_last5=11,
            goals_conceded_last5=9,
            matches_played=23,
            wins=11,
            draws=4,
            losses=8,
            goals_for=48,
            goals_against=38,
            injury_impact=0.72,
            momentum=0.60
        ),
        "Aston Villa": Team(
            name="Aston Villa",
            overall_rating=81,
            attack_rating=83,
            defense_rating=79,
            midfield_rating=80,
            home_performance=1.12,
            away_performance=0.97,
            recent_form=[3, 1, 0, 3, 3],  # WDLWW
            goals_scored_last5=9,
            goals_conceded_last5=6,
            matches_played=23,
            wins=10,
            draws=6,
            losses=7,
            goals_for=39,
            goals_against=34,
            injury_impact=0.78,
            momentum=0.72
        ),
        "Brighton": Team(
            name="Brighton",
            overall_rating=79,
            attack_rating=80,
            defense_rating=77,
            midfield_rating=80,
            home_performance=1.08,
            away_performance=0.95,
            recent_form=[1, 3, 0, 3, 1],  # DWLWD
            goals_scored_last5=8,
            goals_conceded_last5=7,
            matches_played=23,
            wins=9,
            draws=8,
            losses=6,
            goals_for=38,
            goals_against=35,
            injury_impact=0.80,
            momentum=0.68
        ),
        "West Ham": Team(
            name="West Ham",
            overall_rating=77,
            attack_rating=78,
            defense_rating=75,
            midfield_rating=77,
            home_performance=1.07,
            away_performance=0.92,
            recent_form=[0, 1, 3, 0, 1],  # LDWLD
            goals_scored_last5=6,
            goals_conceded_last5=8,
            matches_played=23,
            wins=8,
            draws=7,
            losses=8,
            goals_for=32,
            goals_against=38,
            injury_impact=0.75,
            momentum=0.55
        ),
    }
    
    return teams

# MOTEUR DE PRÉDICTION ML

class PremierLeaguePredictor:
    """Système ML pour prédire les résultats de matchs
    Utilise un modèle basé sur features engineering + probabilités bayésiennes
    """
    
    def __init__(self):
        self.teams = create_premier_league_teams()
        self.historical_head_to_head = self._initialize_h2h()
    
    def _initialize_h2h(self) -> Dict:
        """
        Historique head-to-head simplifié
        En production: base de données complète des derniers matchs
        """
        # Quelques exemples 
        return {
            ("Manchester City", "Liverpool"): {"home_wins": 3, "draws": 2, "away_wins": 5},
            ("Liverpool", "Manchester City"): {"home_wins": 5, "draws": 2, "away_wins": 3},
            ("Arsenal", "Manchester United"): {"home_wins": 6, "draws": 2, "away_wins": 2},
            ("Manchester United", "Arsenal"): {"home_wins": 2, "draws": 2, "away_wins": 6},
        }
    
    def calculate_team_strength(self, team: Team, is_home: bool) -> float:
        """
        Calcule la force globale d'une équipe pour ce match
        Combine tous les facteurs pertinents
        """
        # Force de base
        base_strength = team.overall_rating
        
        # Ajustement home/away
        location_multiplier = team.home_performance if is_home else team.away_performance
        
        # Forme récente (importante)
        form_score = team.get_form_score() / 15  # normalise 0-1
        form_bonus = form_score * 10  # bonus jusqu'à +10
        
        # Momentum
        momentum_bonus = team.momentum * 5  # bonus jusqu'à +5
        
        # Impact des blessures
        injury_penalty = (1 - team.injury_impact) * 8  # pénalité jusqu'à -8
        
        # Force totale
        total_strength = (base_strength + form_bonus + momentum_bonus - injury_penalty) * location_multiplier
        
        return total_strength
    
    def calculate_attack_defense_matchup(self, 
                                        attacker: Team, 
                                        defender: Team,
                                        attacker_home: bool) -> float:
        """
        Calcule l'avantage offensif d'une équipe contre la défense adverse
        Retourne un score 0-100
        """
        # Force d'attaque
        attack_power = attacker.attack_rating
        if attacker_home:
            attack_power *= attacker.home_performance
        else:
            attack_power *= attacker.away_performance
        
        # Force de défense adverse
        defense_power = defender.defense_rating
        if not attacker_home:  # le défenseur est à domicile
            defense_power *= defender.home_performance
        else:
            defense_power *= defender.away_performance
        
        # Forme récente impacte l'attaque
        attacker_form = attacker.get_form_score() / 15
        attack_power *= (0.9 + attacker_form * 0.2)  # boost de 0% à 20%
        
        # Matchup score
        matchup_advantage = (attack_power / (defense_power + 1)) * 50
        
        return min(matchup_advantage, 100)
    
    def calculate_head_to_head_factor(self, home_team: Team, away_team: Team) -> float:
        """
        Facteur basé sur l'historique des confrontations
        Retourne un modificateur -1 à +1
        """
        key = (home_team.name, away_team.name)
        
        if key not in self.historical_head_to_head:
            return 0  # pas d'historique = neutre
        
        h2h = self.historical_head_to_head[key]
        total_matches = h2h["home_wins"] + h2h["draws"] + h2h["away_wins"]
        
        if total_matches == 0:
            return 0
        
        # Avantage basé sur le ratio de victoires
        home_win_ratio = h2h["home_wins"] / total_matches
        away_win_ratio = h2h["away_wins"] / total_matches
        
        return (home_win_ratio - away_win_ratio) * 0.5  # facteur -0.5 à +0.5
    
    def predict_match(self, match: Match) -> Prediction:
        """
        FONCTION PRINCIPALE - Prédit le résultat d'un match
        Utilise une approche multi-facteurs avec ML
        """
        
        home = match.home_team
        away = match.away_team
        
        # 1. Forces globales des équipes
        home_strength = self.calculate_team_strength(home, is_home=True)
        away_strength = self.calculate_team_strength(away, is_home=False)
        
        # 2. Matchups attaque vs défense
        home_attack_advantage = self.calculate_attack_defense_matchup(home, away, attacker_home=True)
        away_attack_advantage = self.calculate_attack_defense_matchup(away, home, attacker_home=False)
        
        # 3. Facteur head-to-head
        h2h_factor = self.calculate_head_to_head_factor(home, away)
        
        # 4. Différence de forme
        home_form = home.get_form_score()
        away_form = away.get_form_score()
        form_difference = (home_form - away_form) / 15  # normalisé
        
        # 5. Calcul du score de domination
        # Score positif = avantage domicile, négatif = avantage extérieur
        dominance_score = (
            (home_strength - away_strength) / 10 +  # différence de force
            (home_attack_advantage - away_attack_advantage) / 50 +  # matchups
            h2h_factor * 2 +  # historique
            form_difference * 3  # forme récente (très important)
        )
        
        # 6. Conversion en probabilités avec fonction sigmoïde améliorée
        # Utilise une distribution qui favorise légèrement les domiciles
        home_advantage_boost = 0.15  # +15% pour l'équipe à domicile
        
        # Probabilité de victoire domicile (avec boost)
        raw_home_prob = 1 / (1 + np.exp(-dominance_score))
        home_win_prob = min(0.85, max(0.10, raw_home_prob + home_advantage_boost))
        
        # Probabilité de victoire extérieure
        away_win_prob = min(0.75, max(0.05, 1 - home_win_prob - 0.25))
        
        # Probabilité de match nul (ce qui reste)
        draw_prob = max(0.10, 1 - home_win_prob - away_win_prob)
        
        # Normaliser pour que la somme = 1
        total = home_win_prob + draw_prob + away_win_prob
        home_win_prob /= total
        draw_prob /= total
        away_win_prob /= total
        
        # 7. Prédire le résultat le plus probable
        if home_win_prob > draw_prob and home_win_prob > away_win_prob:
            predicted_result = MatchResult.HOME_WIN
            confidence = home_win_prob
        elif away_win_prob > draw_prob and away_win_prob > home_win_prob:
            predicted_result = MatchResult.AWAY_WIN
            confidence = away_win_prob
        else:
            predicted_result = MatchResult.DRAW
            confidence = draw_prob
        
        # 8. Prédire le score exact
        predicted_score = self._predict_exact_score(
            home, away, 
            home_attack_advantage, 
            away_attack_advantage,
            dominance_score
        )
        
        # 9. Facteurs clés de la prédiction
        key_factors = {
            "home_strength": round(home_strength, 2),
            "away_strength": round(away_strength, 2),
            "home_form": round(home_form / 3, 2),  # sur 5
            "away_form": round(away_form / 3, 2),
            "home_attack_advantage": round(home_attack_advantage, 2),
            "away_attack_advantage": round(away_attack_advantage, 2),
            "dominance_score": round(dominance_score, 2),
            "h2h_factor": round(h2h_factor, 2)
        }
        
        return Prediction(
            match=match,
            home_win_probability=round(home_win_prob, 3),
            draw_probability=round(draw_prob, 3),
            away_win_probability=round(away_win_prob, 3),
            predicted_result=predicted_result,
            predicted_score=predicted_score,
            confidence=round(confidence, 3),
            key_factors=key_factors
        )
    
    def _predict_exact_score(self, 
                            home: Team, 
                            away: Team,
                            home_attack_adv: float,
                            away_attack_adv: float,
                            dominance: float) -> Tuple[int, int]:
        """
        Prédit le score exact basé sur les forces offensives/défensives
        Utilise une distribution de Poisson pour le réalisme
        """
        # Calculer l'expected goals (xG) pour chaque équipe
        # Basé sur les stats réelles de goals par match
        
        # Goals moyens par match en Premier League: ~2.8 total
        league_avg_goals = 2.8
        
        # xG pour l'équipe à domicile
        home_base_xg = league_avg_goals * 0.55  # domicile score plus
        home_xg = home_base_xg * (home_attack_adv / 50) * (1 + home.momentum * 0.3)
        home_xg *= (home.goals_scored_last5 / 10)  # ajusté par forme offensive
        
        # xG pour l'équipe extérieure
        away_base_xg = league_avg_goals * 0.45
        away_xg = away_base_xg * (away_attack_adv / 50) * (1 + away.momentum * 0.3)
        away_xg *= (away.goals_scored_last5 / 10)
        
        # Ajustement selon la domination
        if dominance > 2:
            home_xg *= 1.2
            away_xg *= 0.8
        elif dominance < -2:
            home_xg *= 0.8
            away_xg *= 1.2
        
        # Limites réalistes
        home_xg = max(0.3, min(4.0, home_xg))
        away_xg = max(0.3, min(4.0, away_xg))
        
        # Générer le score avec distribution de Poisson
        home_goals = int(np.random.poisson(home_xg))
        away_goals = int(np.random.poisson(away_xg))
        
        # Limiter à des scores réalistes
        home_goals = min(home_goals, 6)
        away_goals = min(away_goals, 6)
        
        return (home_goals, away_goals)
    
    def predict_multiple_matches(self, matches: List[Match]) -> List[Prediction]:
        """Prédit plusieurs matchs d'affilée"""
        return [self.predict_match(match) for match in matches]
    
    def get_betting_value(self, prediction: Prediction, odds: Dict[str, float]) -> Dict:
        """
        Analyse la valeur de pari (value betting)
        Compare les probabilités calculées vs les cotes bookmaker
        """
        results = {}
        
        # Expected value pour chaque résultat
        for outcome, prob in [
            ("home_win", prediction.home_win_probability),
            ("draw", prediction.draw_probability),
            ("away_win", prediction.away_win_probability)
        ]:
            if outcome in odds:
                bookmaker_implied_prob = 1 / odds[outcome]
                edge = prob - bookmaker_implied_prob
                expected_value = (prob * (odds[outcome] - 1)) - (1 - prob)
                
                results[outcome] = {
                    "our_probability": prob,
                    "bookmaker_implied_prob": round(bookmaker_implied_prob, 3),
                    "edge": round(edge, 3),
                    "expected_value": round(expected_value, 3),
                    "value_bet": edge > 0.05 and expected_value > 0
                }
        
        return results

# DÉMONSTRATION

def demo():
    """Démo complète du système de prédiction"""
    
    print("=" * 80)
    print("PREMIER LEAGUE MATCH PREDICTOR - ML ALGORITHM")
    print("=" * 80)
    print()
    
    # Initialiser le prédicteur
    predictor = PremierLeaguePredictor()
    teams = predictor.teams
    
    # Créer des matchs à prédire
    upcoming_matches = [
        Match(
            home_team=teams["Liverpool"],
            away_team=teams["Manchester City"],
            date=datetime.now() + timedelta(days=7),
            venue="Anfield"
        ),
        Match(
            home_team=teams["Arsenal"],
            away_team=teams["Chelsea"],
            date=datetime.now() + timedelta(days=7),
            venue="Emirates Stadium"
        ),
        Match(
            home_team=teams["Manchester United"],
            away_team=teams["Tottenham"],
            date=datetime.now() + timedelta(days=8),
            venue="Old Trafford"
        ),
        Match(
            home_team=teams["Newcastle"],
            away_team=teams["Brighton"],
            date=datetime.now() + timedelta(days=8),
            venue="St James' Park"
        ),
        Match(
            home_team=teams["Aston Villa"],
            away_team=teams["West Ham"],
            date=datetime.now() + timedelta(days=9),
            venue="Villa Park"
        ),
    ]
    
    # Prédire tous les matchs
    predictions = predictor.predict_multiple_matches(upcoming_matches)
    
    # Afficher les prédictions
    for i, pred in enumerate(predictions, 1):
        print(f"{'='*80}")
        print(f"MATCH {i}: {pred.match.home_team.name} vs {pred.match.away_team.name}")
        print(f"Venue: {pred.match.venue}")
        print(f"Date: {pred.match.date.strftime('%d/%m/%Y')}")
        print(f"{'='*80}")
        print()
        
        # Statistiques des équipes
        print("📊 STATS DES ÉQUIPES:")
        print(f"  {pred.match.home_team.name} (Domicile):")
        print(f"    • Rating: {pred.match.home_team.overall_rating}/100")
        print(f"    • Forme récente: {pred.match.home_team.get_form_score()}/15 pts sur 5 matchs")
        print(f"    • Buts marqués (5 derniers): {pred.match.home_team.goals_scored_last5}")
        print(f"    • Classement: {pred.match.home_team.get_points()} pts ({pred.match.home_team.wins}V-{pred.match.home_team.draws}N-{pred.match.home_team.losses}D)")
        print()
        print(f"  {pred.match.away_team.name} (Extérieur):")
        print(f"    • Rating: {pred.match.away_team.overall_rating}/100")
        print(f"    • Forme récente: {pred.match.away_team.get_form_score()}/15 pts sur 5 matchs")
        print(f"    • Buts marqués (5 derniers): {pred.match.away_team.goals_scored_last5}")
        print(f"    • Classement: {pred.match.away_team.get_points()} pts ({pred.match.away_team.wins}V-{pred.match.away_team.draws}N-{pred.match.away_team.losses}D)")
        print()
        
        # Prédictions
        print("🔮 PRÉDICTION ML:")
        print(f"  Probabilités:")
        print(f"    Victoire {pred.match.home_team.name}: {pred.home_win_probability*100:.1f}%")
        print(f"    Match nul: {pred.draw_probability*100:.1f}%")
        print(f"    Victoire {pred.match.away_team.name}: {pred.away_win_probability*100:.1f}%")
        print()
        
        # Résultat prédit
        result_emoji = {"home_win": "🏠", "draw": "🤝", "away_win": "✈️"}
        result_text = {
            "home_win": f"Victoire {pred.match.home_team.name}",
            "draw": "Match nul",
            "away_win": f"Victoire {pred.match.away_team.name}"
        }
        print(f"  {result_emoji[pred.predicted_result.value]} RÉSULTAT PRÉDIT: {result_text[pred.predicted_result.value]}")
        print(f"  📊 Score prédit: {pred.predicted_score[0]} - {pred.predicted_score[1]}")
        print(f"  🎯 Confiance: {pred.confidence*100:.1f}%")
        print()
        
        # Facteurs clés
        print("FACTEURS CLÉS:")
        print(f"    • Force domicile: {pred.key_factors['home_strength']:.1f}/100")
        print(f"    • Force extérieur: {pred.key_factors['away_strength']:.1f}/100")
        print(f"    • Avantage attaque domicile: {pred.key_factors['home_attack_advantage']:.1f}/100")
        print(f"    • Avantage attaque extérieur: {pred.key_factors['away_attack_advantage']:.1f}/100")
        print(f"    • Score de domination: {pred.key_factors['dominance_score']:.2f}")
        print()
        
        # Simulation de cotes bookmaker
        if pred.predicted_result == MatchResult.HOME_WIN:
            odds = {"home_win": 1.85, "draw": 3.50, "away_win": 4.20}
        elif pred.predicted_result == MatchResult.AWAY_WIN:
            odds = {"home_win": 3.80, "draw": 3.40, "away_win": 1.95}
        else:
            odds = {"home_win": 2.60, "draw": 3.00, "away_win": 2.90}
        
        # Analyse value betting
        betting_analysis = predictor.get_betting_value(pred, odds)
        
        print("ANALYSE PARIS (Value Betting):")
        print(f"    Cotes bookmaker: {odds['home_win']:.2f} / {odds['draw']:.2f} / {odds['away_win']:.2f}")
        print()
        for outcome, analysis in betting_analysis.items():
            outcome_name = {"home_win": "Victoire domicile", "draw": "Nul", "away_win": "Victoire extérieur"}[outcome]
            if analysis['value_bet']:
                print(f"       VALUE BET DÉTECTÉ: {outcome_name}")
                print(f"       Notre proba: {analysis['our_probability']*100:.1f}% vs Bookmaker: {analysis['bookmaker_implied_prob']*100:.1f}%")
                print(f"       Edge: {analysis['edge']*100:.1f}% | EV: {analysis['expected_value']:.3f}")
        print()
        print()
    
    # Résumé final
    print("=" * 80)
    print("STATISTIQUES DU SYSTÈME:")
    print("=" * 80)
    high_confidence = [p for p in predictions if p.confidence > 0.5]
    value_bets = sum([
        1 for p in predictions 
        for analysis in predictor.get_betting_value(p, {"home_win": 2.0, "draw": 3.0, "away_win": 2.5}).values()
        if analysis['value_bet']
    ])
    
    print(f"Matchs analysés: {len(predictions)}")
    print(f"Prédictions haute confiance (>50%): {len(high_confidence)}")
    print(f"Value bets détectés: {value_bets}")
    print()


if __name__ == "__main__":
    demo()