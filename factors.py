"""
Módulo para cálculo de fatores quantitativos para estratégia de trading de curto prazo
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional


class FactorCalculator:
    """Calcula fatores quantitativos para seleção de ações"""

    def __init__(self):
        self.factors = {}

    def calculate_momentum(self, prices: pd.DataFrame, period: int = 5) -> pd.DataFrame:
        """
        Calcula momentum de curto prazo

        Args:
            prices: DataFrame com preços (colunas = tickers, índice = datas)
            period: Período para cálculo do momentum (padrão: 5 dias)

        Returns:
            DataFrame com scores de momentum normalizados
        """
        returns = prices.pct_change(period)

        # Normaliza cross-sectionally (z-score)
        momentum_scores = (returns - returns.mean(axis=1).values.reshape(-1, 1)) / \
                         returns.std(axis=1).values.reshape(-1, 1)

        return momentum_scores

    def calculate_mean_reversion(self, prices: pd.DataFrame,
                                 lookback: int = 20,
                                 signal_period: int = 2) -> pd.DataFrame:
        """
        Calcula sinal de reversão à média

        Args:
            prices: DataFrame com preços
            lookback: Período para cálculo da média móvel
            signal_period: Período para detectar desvios (padrão: 2 dias)

        Returns:
            DataFrame com scores de reversão (negativo = sobrecomprado, positivo = sobrevendido)
        """
        # Calcula média móvel
        ma = prices.rolling(window=lookback).mean()

        # Calcula desvio padrão
        std = prices.rolling(window=lookback).std()

        # Z-score: quantos desvios padrão o preço está da média
        z_score = (prices - ma) / std

        # Retorna o inverso (queremos comprar quando está abaixo da média)
        mean_reversion_scores = -z_score

        return mean_reversion_scores

    def calculate_volatility(self, returns: pd.DataFrame, period: int = 20) -> pd.DataFrame:
        """
        Calcula volatilidade realizada

        Args:
            returns: DataFrame com retornos
            period: Período para cálculo da volatilidade

        Returns:
            DataFrame com volatilidade normalizada (invertida - preferimos baixa vol)
        """
        volatility = returns.rolling(window=period).std() * np.sqrt(252)

        # Normaliza e inverte (preferimos baixa volatilidade)
        vol_scores = -(volatility - volatility.mean(axis=1).values.reshape(-1, 1)) / \
                     volatility.std(axis=1).values.reshape(-1, 1)

        return vol_scores

    def calculate_volume_factor(self, volumes: pd.DataFrame,
                               prices: pd.DataFrame,
                               period: int = 20) -> pd.DataFrame:
        """
        Calcula fator baseado em volume (liquidez)

        Args:
            volumes: DataFrame com volumes
            prices: DataFrame com preços
            period: Período para cálculo

        Returns:
            DataFrame com scores de liquidez normalizados
        """
        # Volume monetário médio
        dollar_volume = (volumes * prices).rolling(window=period).mean()

        # Normaliza cross-sectionally
        volume_scores = (dollar_volume - dollar_volume.mean(axis=1).values.reshape(-1, 1)) / \
                       dollar_volume.std(axis=1).values.reshape(-1, 1)

        return volume_scores

    def calculate_rsi(self, prices: pd.DataFrame, period: int = 14) -> pd.DataFrame:
        """
        Calcula RSI (Relative Strength Index)

        Args:
            prices: DataFrame com preços
            period: Período para cálculo do RSI

        Returns:
            DataFrame com RSI (0-100)
        """
        delta = prices.diff()

        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()

        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))

        # Converte para sinal: sobrevendido (RSI < 30) = positivo, sobrecomprado (RSI > 70) = negativo
        rsi_signal = pd.DataFrame(np.where(rsi < 30, (30 - rsi) / 10,
                                          np.where(rsi > 70, (70 - rsi) / 10, 0)),
                                 index=rsi.index, columns=rsi.columns)

        return rsi_signal

    def combine_factors(self, factor_dict: Dict[str, pd.DataFrame],
                       weights: Optional[Dict[str, float]] = None) -> pd.DataFrame:
        """
        Combina múltiplos fatores com pesos especificados

        Args:
            factor_dict: Dicionário com nome do fator e DataFrame de scores
            weights: Dicionário com pesos para cada fator (soma = 1.0)

        Returns:
            DataFrame com score combinado
        """
        if weights is None:
            # Pesos iguais por padrão
            weights = {name: 1.0 / len(factor_dict) for name in factor_dict.keys()}

        # Normaliza pesos para somar 1
        total_weight = sum(weights.values())
        weights = {k: v / total_weight for k, v in weights.items()}

        # Combina fatores
        combined_score = pd.DataFrame(0,
                                     index=list(factor_dict.values())[0].index,
                                     columns=list(factor_dict.values())[0].columns)

        for factor_name, factor_scores in factor_dict.items():
            if factor_name in weights:
                combined_score += factor_scores * weights[factor_name]

        return combined_score
