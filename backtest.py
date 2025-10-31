"""
Framework de backtesting para estratégias de trading
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional
from datetime import datetime, timedelta
from strategy import ShortTermFactorStrategy, PortfolioMetrics


class Backtester:
    """
    Framework para backtesting de estratégias de trading
    """

    def __init__(self,
                 strategy: ShortTermFactorStrategy,
                 initial_capital: float = 100000.0,
                 commission: float = 0.001,  # 0.1% por trade
                 slippage: float = 0.0005):  # 0.05% slippage
        """
        Inicializa o backtester

        Args:
            strategy: Instância da estratégia a ser testada
            initial_capital: Capital inicial
            commission: Taxa de corretagem (fração)
            slippage: Slippage estimado (fração)
        """
        self.strategy = strategy
        self.initial_capital = initial_capital
        self.commission = commission
        self.slippage = slippage

        # Resultados do backtest
        self.portfolio_values = []
        self.positions_history = []
        self.trades = []
        self.dates = []

    def run(self,
            prices: pd.DataFrame,
            volumes: pd.DataFrame,
            start_date: Optional[str] = None,
            end_date: Optional[str] = None) -> pd.DataFrame:
        """
        Executa o backtest

        Args:
            prices: DataFrame com preços (colunas = tickers, índice = datas)
            volumes: DataFrame com volumes
            start_date: Data de início (formato 'YYYY-MM-DD')
            end_date: Data de fim

        Returns:
            DataFrame com resultados do backtest
        """
        # Filtra datas
        if start_date:
            prices = prices[prices.index >= start_date]
            volumes = volumes[volumes.index >= start_date]
        if end_date:
            prices = prices[prices.index <= end_date]
            volumes = volumes[volumes.index <= end_date]

        # Inicializa
        current_capital = self.initial_capital
        current_positions = {}  # {ticker: quantidade}
        last_rebalance_date = None

        # Itera sobre cada dia de trading
        for date in prices.index[20:]:  # Começa após 20 dias para ter dados suficientes
            # Pega dados até a data atual (lookback)
            historical_prices = prices.loc[:date]
            historical_volumes = volumes.loc[:date]

            # Verifica se deve rebalancear
            should_rebalance = False
            if last_rebalance_date is None:
                should_rebalance = True
            else:
                days_since_rebalance = len(prices.loc[last_rebalance_date:date]) - 1
                if days_since_rebalance >= self.strategy.holding_period:
                    should_rebalance = True

            # Calcula valor atual do portfolio
            portfolio_value = current_capital
            if current_positions:
                for ticker, qty in current_positions.items():
                    if ticker in prices.columns:
                        portfolio_value += qty * prices.loc[date, ticker]

            # Rebalanceia se necessário
            if should_rebalance:
                # Vende todas as posições atuais
                if current_positions:
                    for ticker, qty in current_positions.items():
                        if ticker in prices.columns:
                            sell_price = prices.loc[date, ticker] * (1 - self.slippage)
                            proceeds = qty * sell_price
                            commission_cost = proceeds * self.commission
                            current_capital += proceeds - commission_cost

                            self.trades.append({
                                'date': date,
                                'ticker': ticker,
                                'action': 'SELL',
                                'quantity': qty,
                                'price': sell_price,
                                'value': proceeds
                            })

                    current_positions = {}

                # Gera novo portfolio
                new_portfolio = self.strategy.generate_portfolio(
                    historical_prices,
                    historical_volumes,
                    equal_weight=True
                )

                # Compra novas posições
                if new_portfolio:
                    for ticker, weight in new_portfolio.items():
                        if ticker in prices.columns:
                            allocation = current_capital * weight
                            buy_price = prices.loc[date, ticker] * (1 + self.slippage)
                            commission_cost = allocation * self.commission
                            qty = (allocation - commission_cost) / buy_price

                            current_positions[ticker] = qty
                            current_capital -= allocation

                            self.trades.append({
                                'date': date,
                                'ticker': ticker,
                                'action': 'BUY',
                                'quantity': qty,
                                'price': buy_price,
                                'value': allocation
                            })

                last_rebalance_date = date

            # Recalcula valor do portfolio após rebalanceamento
            portfolio_value = current_capital
            if current_positions:
                for ticker, qty in current_positions.items():
                    if ticker in prices.columns:
                        portfolio_value += qty * prices.loc[date, ticker]

            # Salva estado
            self.portfolio_values.append(portfolio_value)
            self.positions_history.append(current_positions.copy())
            self.dates.append(date)

        # Cria DataFrame com resultados
        results = pd.DataFrame({
            'date': self.dates,
            'portfolio_value': self.portfolio_values
        }).set_index('date')

        return results

    def get_trades_df(self) -> pd.DataFrame:
        """Retorna DataFrame com histórico de trades"""
        if not self.trades:
            return pd.DataFrame()
        return pd.DataFrame(self.trades)

    def plot_results(self, results: pd.DataFrame, benchmark: Optional[pd.Series] = None):
        """
        Plota resultados do backtest

        Args:
            results: DataFrame com resultados
            benchmark: Series com benchmark para comparação (opcional)
        """
        try:
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(2, 1, figsize=(12, 8))

            # Plot 1: Portfolio value
            ax1 = axes[0]
            portfolio_normalized = results['portfolio_value'] / results['portfolio_value'].iloc[0] * 100
            ax1.plot(portfolio_normalized.index, portfolio_normalized.values, label='Strategy', linewidth=2)

            if benchmark is not None:
                benchmark_normalized = benchmark / benchmark.iloc[0] * 100
                ax1.plot(benchmark.index, benchmark_normalized.values,
                        label='Benchmark', linewidth=2, alpha=0.7)

            ax1.set_title('Portfolio Performance', fontsize=14, fontweight='bold')
            ax1.set_ylabel('Normalized Value (Base 100)', fontsize=12)
            ax1.legend()
            ax1.grid(True, alpha=0.3)

            # Plot 2: Drawdown
            ax2 = axes[1]
            cumulative = results['portfolio_value'] / results['portfolio_value'].iloc[0]
            running_max = cumulative.expanding().max()
            drawdown = (cumulative - running_max) / running_max * 100

            ax2.fill_between(drawdown.index, drawdown.values, 0, alpha=0.3, color='red')
            ax2.plot(drawdown.index, drawdown.values, color='red', linewidth=1)
            ax2.set_title('Drawdown', fontsize=14, fontweight='bold')
            ax2.set_ylabel('Drawdown (%)', fontsize=12)
            ax2.set_xlabel('Date', fontsize=12)
            ax2.grid(True, alpha=0.3)

            plt.tight_layout()
            plt.show()

        except ImportError:
            print("Matplotlib não disponível para plotar gráficos")

    def print_summary(self, results: pd.DataFrame):
        """Imprime resumo do backtest"""
        returns = results['portfolio_value'].pct_change().dropna()

        PortfolioMetrics.print_summary(
            results['portfolio_value'],
            returns,
            strategy_name="Short-Term Factor Strategy"
        )

        # Estatísticas adicionais
        print("Additional Statistics:")
        print(f"  Total Trades:       {len(self.trades):>8}")
        print(f"  Avg Days in Trade:  {self.strategy.holding_period:>8}")

        if self.trades:
            trades_df = self.get_trades_df()
            buys = trades_df[trades_df['action'] == 'BUY']
            print(f"  Avg Position Size:  ${buys['value'].mean():>8,.2f}")
