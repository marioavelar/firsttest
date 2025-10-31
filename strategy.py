"""
Estratégia de trading baseada em fatores para equities com holding period curto
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from factors import FactorCalculator


class ShortTermFactorStrategy:
    """
    Estratégia de trading baseada em fatores quantitativos
    com holding period de 1-5 dias
    """

    def __init__(self,
                 holding_period: int = 3,
                 top_n: int = 10,
                 factor_weights: Optional[Dict[str, float]] = None):
        """
        Inicializa a estratégia

        Args:
            holding_period: Número de dias para manter posições (1-5)
            top_n: Número de ações para comprar (top ranked)
            factor_weights: Pesos para cada fator na composição do score
        """
        self.holding_period = holding_period
        self.top_n = top_n
        self.calculator = FactorCalculator()

        # Pesos padrão dos fatores
        if factor_weights is None:
            self.factor_weights = {
                'momentum': 0.25,
                'mean_reversion': 0.30,
                'volatility': 0.20,
                'volume': 0.15,
                'rsi': 0.10
            }
        else:
            self.factor_weights = factor_weights

        self.positions = None
        self.entry_dates = None

    def calculate_all_factors(self,
                             prices: pd.DataFrame,
                             volumes: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """
        Calcula todos os fatores

        Args:
            prices: DataFrame com preços de fechamento
            volumes: DataFrame com volumes

        Returns:
            Dicionário com todos os fatores calculados
        """
        returns = prices.pct_change()

        factors = {
            'momentum': self.calculator.calculate_momentum(prices, period=5),
            'mean_reversion': self.calculator.calculate_mean_reversion(prices, lookback=20, signal_period=2),
            'volatility': self.calculator.calculate_volatility(returns, period=20),
            'volume': self.calculator.calculate_volume_factor(volumes, prices, period=20),
            'rsi': self.calculator.calculate_rsi(prices, period=14)
        }

        return factors

    def generate_signals(self,
                        prices: pd.DataFrame,
                        volumes: pd.DataFrame,
                        date: Optional[pd.Timestamp] = None) -> pd.Series:
        """
        Gera sinais de trading para uma data específica

        Args:
            prices: DataFrame com preços históricos
            volumes: DataFrame com volumes históricos
            date: Data para gerar sinais (se None, usa última data disponível)

        Returns:
            Series com scores para cada ticker na data especificada
        """
        # Calcula todos os fatores
        factors = self.calculate_all_factors(prices, volumes)

        # Combina fatores com pesos
        combined_score = self.calculator.combine_factors(factors, self.factor_weights)

        # Retorna scores para a data especificada
        if date is None:
            date = combined_score.index[-1]

        signals = combined_score.loc[date]

        return signals

    def select_stocks(self, signals: pd.Series, min_signal: float = 0.0) -> List[str]:
        """
        Seleciona top N ações baseado nos sinais

        Args:
            signals: Series com scores para cada ticker
            min_signal: Score mínimo para considerar a ação

        Returns:
            Lista de tickers selecionados
        """
        # Remove NaN
        valid_signals = signals.dropna()

        # Filtra por score mínimo
        valid_signals = valid_signals[valid_signals >= min_signal]

        # Seleciona top N
        top_stocks = valid_signals.nlargest(self.top_n)

        return list(top_stocks.index)

    def generate_portfolio(self,
                          prices: pd.DataFrame,
                          volumes: pd.DataFrame,
                          equal_weight: bool = True) -> Dict[str, float]:
        """
        Gera portfolio com pesos para cada ação

        Args:
            prices: DataFrame com preços
            volumes: DataFrame com volumes
            equal_weight: Se True, usa pesos iguais; se False, pondera por score

        Returns:
            Dicionário com ticker e peso (soma = 1.0)
        """
        # Gera sinais
        signals = self.generate_signals(prices, volumes)

        # Seleciona ações
        selected_stocks = self.select_stocks(signals)

        if len(selected_stocks) == 0:
            return {}

        # Calcula pesos
        if equal_weight:
            weight = 1.0 / len(selected_stocks)
            portfolio = {ticker: weight for ticker in selected_stocks}
        else:
            # Pondera por score (normalizado)
            scores = signals[selected_stocks]
            scores = scores / scores.sum()
            portfolio = scores.to_dict()

        return portfolio

    def should_rebalance(self, current_date: pd.Timestamp) -> bool:
        """
        Verifica se deve rebalancear o portfolio

        Args:
            current_date: Data atual

        Returns:
            True se deve rebalancear
        """
        if self.entry_dates is None:
            return True

        # Rebalanceia após holding_period dias
        days_held = (current_date - self.entry_dates).days

        return days_held >= self.holding_period

    def get_current_positions(self) -> Optional[Dict[str, float]]:
        """Retorna posições atuais"""
        return self.positions

    def update_positions(self, portfolio: Dict[str, float], date: pd.Timestamp):
        """Atualiza posições atuais"""
        self.positions = portfolio
        self.entry_dates = date


class PortfolioMetrics:
    """Calcula métricas de performance do portfolio"""

    @staticmethod
    def calculate_returns(portfolio_values: pd.Series) -> pd.Series:
        """Calcula retornos do portfolio"""
        return portfolio_values.pct_change()

    @staticmethod
    def calculate_sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.0) -> float:
        """
        Calcula Sharpe Ratio

        Args:
            returns: Series de retornos
            risk_free_rate: Taxa livre de risco anualizada

        Returns:
            Sharpe Ratio anualizado
        """
        excess_returns = returns - risk_free_rate / 252
        sharpe = np.sqrt(252) * excess_returns.mean() / excess_returns.std()
        return sharpe

    @staticmethod
    def calculate_max_drawdown(portfolio_values: pd.Series) -> float:
        """
        Calcula maximum drawdown

        Args:
            portfolio_values: Series com valores do portfolio

        Returns:
            Maximum drawdown (%)
        """
        cumulative = portfolio_values / portfolio_values.iloc[0]
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        return drawdown.min()

    @staticmethod
    def calculate_win_rate(returns: pd.Series) -> float:
        """Calcula taxa de acerto (% de dias positivos)"""
        return (returns > 0).sum() / len(returns)

    @staticmethod
    def print_summary(portfolio_values: pd.Series,
                     returns: pd.Series,
                     strategy_name: str = "Strategy"):
        """Imprime resumo de performance"""
        total_return = (portfolio_values.iloc[-1] / portfolio_values.iloc[0] - 1) * 100
        sharpe = PortfolioMetrics.calculate_sharpe_ratio(returns)
        max_dd = PortfolioMetrics.calculate_max_drawdown(portfolio_values) * 100
        win_rate = PortfolioMetrics.calculate_win_rate(returns) * 100

        print(f"\n{'='*50}")
        print(f"{strategy_name} - Performance Summary")
        print(f"{'='*50}")
        print(f"Total Return:       {total_return:>8.2f}%")
        print(f"Sharpe Ratio:       {sharpe:>8.2f}")
        print(f"Max Drawdown:       {max_dd:>8.2f}%")
        print(f"Win Rate:           {win_rate:>8.2f}%")
        print(f"Total Days:         {len(returns):>8}")
        print(f"{'='*50}\n")
