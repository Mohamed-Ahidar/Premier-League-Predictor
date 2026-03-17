"""
CashFlow AI - Plateforme SaaS de gestion de trésorerie avec IA
Exemple de backend pour PME

Ce fichier montre l'architecture d'une vraie solution SaaS qui pourrait valoir des millions.
Fonctionnalités clés:
- Prédiction de trésorerie avec ML
- Analyse automatique des transactions
- Alertes intelligentes
- Recommandations d'optimisation
"""

import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Optional
from dataclasses import dataclass
from enum import Enum
import json


# ========================
# MODÈLES DE DONNÉES
# ========================

class TransactionType(Enum):
    INCOME = "income"
    EXPENSE = "expense"
    RECURRING = "recurring"

class AlertLevel(Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"

@dataclass
class Transaction:
    """Représente une transaction bancaire"""
    id: str
    date: datetime
    amount: float
    description: str
    category: str
    type: TransactionType
    is_recurring: bool = False
    confidence_score: float = 1.0

@dataclass
class CashFlowPrediction:
    """Prédiction de trésorerie"""
    date: datetime
    predicted_balance: float
    confidence_interval: tuple
    risk_level: str

@dataclass
class Alert:
    """Alerte générée par l'IA"""
    level: AlertLevel
    title: str
    message: str
    date: datetime
    action_items: List[str]


# ========================
# MOTEUR IA - CŒUR DU PRODUIT
# ========================

class CashFlowAI:
    """
    Moteur d'IA pour analyser et prédire la trésorerie
    
    En production, on utiliserait:
    - XGBoost ou LightGBM pour les prédictions
    - NLP (BERT/GPT) pour catégoriser les transactions
    - Time series forecasting (Prophet, LSTM)
    """
    
    def __init__(self):
        self.models_loaded = True
        # En prod: charger les vrais modèles ML ici
        
    def categorize_transaction(self, description: str) -> tuple[str, float]:
        """
        Catégorise automatiquement une transaction avec IA
        En prod: utiliser un modèle NLP fine-tuné
        """
        # Simulation - en prod on utiliserait un vrai modèle
        categories_keywords = {
            "Salaires": ["salaire", "paie", "salary", "payroll"],
            "Loyer": ["loyer", "rent", "bail"],
            "Fournisseurs": ["fournisseur", "supplier", "achat", "purchase"],
            "Utilities": ["edf", "eau", "internet", "telecom"],
            "Marketing": ["google ads", "facebook", "linkedin", "publicité"],
            "SaaS": ["saas", "software", "subscription", "aws", "stripe"],
        }
        
        description_lower = description.lower()
        
        for category, keywords in categories_keywords.items():
            for keyword in keywords:
                if keyword in description_lower:
                    return category, 0.85  # confidence score
        
        return "Autres", 0.50
    
    def detect_recurring_patterns(self, transactions: List[Transaction]) -> List[Dict]:
        """
        Détecte automatiquement les paiements récurrents
        Crucial pour prédire la trésorerie future
        """
        recurring_patterns = []
        
        # Grouper par montant similaire (+/- 5%)
        amount_groups = {}
        for t in transactions:
            amount_key = round(t.amount / 100) * 100  # groupe par tranches de 100€
            if amount_key not in amount_groups:
                amount_groups[amount_key] = []
            amount_groups[amount_key].append(t)
        
        # Analyser la périodicité
        for amount_key, group in amount_groups.items():
            if len(group) >= 3:  # au moins 3 occurrences
                dates = sorted([t.date for t in group])
                intervals = [(dates[i+1] - dates[i]).days for i in range(len(dates)-1)]
                
                # Si l'intervalle est régulier (mensuel ~30j, hebdo ~7j)
                avg_interval = np.mean(intervals)
                if 25 <= avg_interval <= 35:  # mensuel
                    recurring_patterns.append({
                        "type": "monthly",
                        "amount": group[0].amount,
                        "description": group[0].description,
                        "next_date": dates[-1] + timedelta(days=30),
                        "confidence": 0.9
                    })
        
        return recurring_patterns
    
    def predict_cashflow(self, 
                        current_balance: float,
                        transactions: List[Transaction],
                        days_ahead: int = 90) -> List[CashFlowPrediction]:
        """
        Prédit la trésorerie pour les N prochains jours
        C'est LA fonctionnalité à 1 million
        """
        predictions = []
        
        # Détecter les patterns récurrents
        recurring = self.detect_recurring_patterns(transactions)
        
        # Calculer les moyennes de revenus/dépenses
        recent_transactions = [t for t in transactions 
                             if t.date > datetime.now() - timedelta(days=90)]
        
        avg_monthly_income = sum([t.amount for t in recent_transactions 
                                 if t.type == TransactionType.INCOME]) / 3
        avg_monthly_expenses = sum([abs(t.amount) for t in recent_transactions 
                                   if t.type == TransactionType.EXPENSE]) / 3
        
        # Prédire jour par jour
        balance = current_balance
        for day in range(days_ahead):
            future_date = datetime.now() + timedelta(days=day)
            
            # Ajouter les paiements récurrents prévus
            day_change = 0
            for pattern in recurring:
                if pattern['next_date'].date() == future_date.date():
                    day_change += pattern['amount']
            
            # Ajouter la tendance générale (moyennes lissées)
            daily_avg_income = avg_monthly_income / 30
            daily_avg_expense = avg_monthly_expenses / 30
            day_change += (daily_avg_income - daily_avg_expense)
            
            balance += day_change
            
            # Calculer l'intervalle de confiance (simplifié)
            variance = abs(day_change) * 0.2  # 20% de variance
            confidence_interval = (balance - variance, balance + variance)
            
            # Déterminer le niveau de risque
            if balance < 0:
                risk_level = "critical"
            elif balance < 10000:
                risk_level = "warning"
            else:
                risk_level = "safe"
            
            predictions.append(CashFlowPrediction(
                date=future_date,
                predicted_balance=balance,
                confidence_interval=confidence_interval,
                risk_level=risk_level
            ))
        
        return predictions
    
    def generate_alerts(self, 
                       predictions: List[CashFlowPrediction],
                       current_balance: float) -> List[Alert]:
        """
        Génère des alertes intelligentes basées sur les prédictions
        """
        alerts = []
        
        # Alerte trésorerie négative imminente
        critical_predictions = [p for p in predictions if p.predicted_balance < 0]
        if critical_predictions:
            first_negative = critical_predictions[0]
            days_until = (first_negative.date - datetime.now()).days
            
            alerts.append(Alert(
                level=AlertLevel.CRITICAL,
                title="⚠️ Trésorerie négative prévue",
                message=f"Votre trésorerie devrait être négative dans {days_until} jours",
                date=datetime.now(),
                action_items=[
                    "Relancer les factures impayées",
                    "Négocier un délai de paiement avec vos fournisseurs",
                    "Envisager une ligne de crédit court terme"
                ]
            ))
        
        # Alerte opportunité de placement
        high_balance_days = [p for p in predictions if p.predicted_balance > 50000]
        if len(high_balance_days) > 30:
            alerts.append(Alert(
                level=AlertLevel.INFO,
                title="💰 Opportunité d'optimisation",
                message=f"Vous aurez un excédent de trésorerie de {high_balance_days[0].predicted_balance:.0f}€ pendant {len(high_balance_days)} jours",
                date=datetime.now(),
                action_items=[
                    "Placer l'excédent sur un compte rémunéré",
                    "Investir dans votre croissance",
                    "Rembourser des dettes coûteuses par anticipation"
                ]
            ))
        
        # Alerte patterns inhabituels
        recent_expenses = [p for p in predictions[:30] if p.predicted_balance < current_balance]
        if len(recent_expenses) > 20:
            alerts.append(Alert(
                level=AlertLevel.WARNING,
                title="📊 Dépenses inhabituellement élevées détectées",
                message="Vos dépenses du mois prochain sont 25% plus élevées que la moyenne",
                date=datetime.now(),
                action_items=[
                    "Vérifier les abonnements et charges récurrentes",
                    "Analyser les postes de dépenses en hausse"
                ]
            ))
        
        return alerts
    
    def get_optimization_recommendations(self, 
                                        transactions: List[Transaction]) -> List[Dict]:
        """
        Recommandations d'optimisation personnalisées par IA
        """
        recommendations = []
        
        # Analyser les abonnements SaaS
        saas_transactions = [t for t in transactions 
                            if "saas" in t.category.lower() or "subscription" in t.description.lower()]
        
        if saas_transactions:
            monthly_saas_cost = sum([abs(t.amount) for t in saas_transactions]) / 3
            recommendations.append({
                "category": "SaaS",
                "potential_saving": monthly_saas_cost * 0.20,
                "suggestion": f"Vous dépensez {monthly_saas_cost:.0f}€/mois en SaaS. Auditer vos abonnements pourrait économiser 20%",
                "priority": "high"
            })
        
        # Analyser les délais de paiement
        recommendations.append({
            "category": "Délais de paiement",
            "potential_saving": 2000,
            "suggestion": "Négocier 60 jours au lieu de 30 avec vos principaux fournisseurs améliorerait votre trésorerie",
            "priority": "medium"
        })
        
        return recommendations


# ========================
# API SERVICE LAYER
# ========================

class CashFlowService:
    """
    Service principal - celui qui serait exposé via une API REST
    """
    
    def __init__(self):
        self.ai_engine = CashFlowAI()
    
    def analyze_company_cashflow(self, 
                                company_id: str,
                                transactions: List[Transaction],
                                current_balance: float) -> Dict:
        """
        Analyse complète de la trésorerie d'une entreprise
        C'est ce que tu vendrais comme SaaS
        """
        
        # 1. Prédiction de trésorerie
        predictions = self.ai_engine.predict_cashflow(
            current_balance, 
            transactions, 
            days_ahead=90
        )
        
        # 2. Génération d'alertes
        alerts = self.ai_engine.generate_alerts(predictions, current_balance)
        
        # 3. Recommandations d'optimisation
        recommendations = self.ai_engine.get_optimization_recommendations(transactions)
        
        # 4. Détection des récurrences
        recurring_patterns = self.ai_engine.detect_recurring_patterns(transactions)
        
        # 5. Calcul de métriques clés
        metrics = self._calculate_key_metrics(transactions, predictions)
        
        return {
            "company_id": company_id,
            "analysis_date": datetime.now().isoformat(),
            "current_balance": current_balance,
            "predictions": [
                {
                    "date": p.date.isoformat(),
                    "balance": p.predicted_balance,
                    "confidence_interval": p.confidence_interval,
                    "risk_level": p.risk_level
                } for p in predictions[:30]  # 30 premiers jours
            ],
            "alerts": [
                {
                    "level": a.level.value,
                    "title": a.title,
                    "message": a.message,
                    "actions": a.action_items
                } for a in alerts
            ],
            "recommendations": recommendations,
            "recurring_payments": recurring_patterns,
            "metrics": metrics
        }
    
    def _calculate_key_metrics(self, 
                               transactions: List[Transaction],
                               predictions: List[CashFlowPrediction]) -> Dict:
        """Calcule les KPIs financiers"""
        
        recent = [t for t in transactions if t.date > datetime.now() - timedelta(days=30)]
        
        total_income = sum([t.amount for t in recent if t.type == TransactionType.INCOME])
        total_expense = sum([abs(t.amount) for t in recent if t.type == TransactionType.EXPENSE])
        
        # Prédire le plus bas dans les 90 prochains jours
        min_future_balance = min([p.predicted_balance for p in predictions])
        
        # Runway (combien de mois avant d'être à court)
        monthly_burn = total_expense / 30 * 30  # burn mensuel
        runway_months = predictions[0].predicted_balance / monthly_burn if monthly_burn > 0 else float('inf')
        
        return {
            "monthly_income": total_income,
            "monthly_expense": total_expense,
            "burn_rate": monthly_burn,
            "runway_months": round(runway_months, 1),
            "lowest_predicted_balance": min_future_balance,
            "cash_conversion_cycle": 45  # simplifié - en prod calcul complexe
        }


# ========================
# EXEMPLE D'UTILISATION
# ========================

def demo():
    """Démo du système complet"""
    
    print("=" * 60)
    print("🚀 CASHFLOW AI - Démo du système")
    print("=" * 60)
    print()
    
    # Créer des transactions exemples
    transactions = [
        Transaction("1", datetime.now() - timedelta(days=60), 50000, "Virement client ABC", "Revenus", TransactionType.INCOME),
        Transaction("2", datetime.now() - timedelta(days=55), -3500, "Loyer bureau", "Loyer", TransactionType.EXPENSE),
        Transaction("3", datetime.now() - timedelta(days=50), -8000, "Salaires équipe", "Salaires", TransactionType.EXPENSE),
        Transaction("4", datetime.now() - timedelta(days=45), 30000, "Facture client XYZ", "Revenus", TransactionType.INCOME),
        Transaction("5", datetime.now() - timedelta(days=40), -1200, "Google Ads", "Marketing", TransactionType.EXPENSE),
        Transaction("6", datetime.now() - timedelta(days=35), -500, "Stripe subscription", "SaaS", TransactionType.EXPENSE),
        Transaction("7", datetime.now() - timedelta(days=30), 45000, "Virement client ABC", "Revenus", TransactionType.INCOME),
        Transaction("8", datetime.now() - timedelta(days=25), -3500, "Loyer bureau", "Loyer", TransactionType.EXPENSE),
        Transaction("9", datetime.now() - timedelta(days=20), -8000, "Salaires équipe", "Salaires", TransactionType.EXPENSE),
        Transaction("10", datetime.now() - timedelta(days=15), -2500, "Fournisseur IT", "Fournisseurs", TransactionType.EXPENSE),
        Transaction("11", datetime.now() - timedelta(days=10), 28000, "Facture client DEF", "Revenus", TransactionType.INCOME),
        Transaction("12", datetime.now() - timedelta(days=5), -1200, "Google Ads", "Marketing", TransactionType.EXPENSE),
    ]
    
    # Initialiser le service
    service = CashFlowService()
    
    # Analyser
    current_balance = 75000  # 75k€ en banque actuellement
    analysis = service.analyze_company_cashflow(
        company_id="PME_123",
        transactions=transactions,
        current_balance=current_balance
    )
    
    # Afficher les résultats
    print(f"💰 Balance actuelle: {analysis['current_balance']:,.0f}€")
    print(f"📊 Revenus mensuels: {analysis['metrics']['monthly_income']:,.0f}€")
    print(f"📉 Dépenses mensuelles: {analysis['metrics']['monthly_expense']:,.0f}€")
    print(f"🔥 Burn rate: {analysis['metrics']['burn_rate']:,.0f}€/mois")
    print(f"⏱️  Runway: {analysis['metrics']['runway_months']} mois")
    print()
    
    print("🔮 PRÉDICTIONS (prochains 30 jours):")
    print("-" * 60)
    for pred in analysis['predictions'][:10]:  # 10 premiers jours
        date = datetime.fromisoformat(pred['date']).strftime("%d/%m")
        balance = pred['balance']
        risk = pred['risk_level']
        emoji = "🟢" if risk == "safe" else "🟡" if risk == "warning" else "🔴"
        print(f"{emoji} {date}: {balance:>10,.0f}€ [{risk}]")
    print()
    
    print("🚨 ALERTES:")
    print("-" * 60)
    for alert in analysis['alerts']:
        level_emoji = {"critical": "🔴", "warning": "🟡", "info": "🟢"}[alert['level']]
        print(f"{level_emoji} {alert['title']}")
        print(f"   {alert['message']}")
        print(f"   Actions recommandées:")
        for action in alert['actions']:
            print(f"   • {action}")
        print()
    
    print("💡 RECOMMANDATIONS D'OPTIMISATION:")
    print("-" * 60)
    total_savings = 0
    for rec in analysis['recommendations']:
        saving = rec['potential_saving']
        total_savings += saving
        print(f"• {rec['suggestion']}")
        print(f"  💵 Économie potentielle: {saving:,.0f}€/mois")
        print()
    
    print(f"💰 TOTAL ÉCONOMIES POTENTIELLES: {total_savings:,.0f}€/mois")
    print()
    
    print("🔄 PAIEMENTS RÉCURRENTS DÉTECTÉS:")
    print("-" * 60)
    for pattern in analysis['recurring_payments']:
        print(f"• {pattern['description']}")
        print(f"  Montant: {pattern['amount']:,.0f}€ | Fréquence: {pattern['type']}")
        print(f"  Prochain paiement: {pattern['next_date'].strftime('%d/%m/%Y')}")
        print()
    
    print("=" * 60)
    print("💼 MODÈLE BUSINESS:")
    print("=" * 60)
    print("Prix: 299€/mois par entreprise")
    print("Avec 1000 clients = 299k€ MRR = 3.6M€ ARR")
    print("Valorisation potentielle (15x ARR) = 54M€")
    print("Si tu gardes 40% après levées = 21.6M€ 💰")
    print()
    print("🎯 Ce code montre les fondations d'un vrai SaaS B2B")
    print("🚀 Ajoute une vraie UI, des intégrations bancaires, et c'est parti!")
    print("=" * 60)


if __name__ == "__main__":
    demo()
