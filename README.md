# Estratégia de Trading Baseada em Fatores para Equities

Estratégia quantitativa de trading para ações com **holding period curto** (1-5 dias), baseada em múltiplos fatores estatísticos.

## 📊 Visão Geral

Esta estratégia combina diversos fatores quantitativos para selecionar as melhores ações para trading de curto prazo:

- **Momentum** (5 dias): Captura tendências de curto prazo
- **Mean Reversion** (20 dias): Identifica reversões à média
- **Volatilidade**: Prefere ações com baixa volatilidade
- **Volume/Liquidez**: Garante liquidez suficiente
- **RSI**: Identifica condições de sobrecompra/sobrevenda

## 🚀 Quick Start

### Instalação

```bash
pip install -r requirements.txt
```

### Uso Básico

```python
from strategy import ShortTermFactorStrategy
from backtest import Backtester

# Configura estratégia
strategy = ShortTermFactorStrategy(
    holding_period=3,  # Mantém posições por 3 dias
    top_n=10,          # Seleciona top 10 ações
    factor_weights={
        'momentum': 0.25,
        'mean_reversion': 0.30,
        'volatility': 0.20,
        'volume': 0.15,
        'rsi': 0.10
    }
)

# Executa backtest
backtester = Backtester(
    strategy=strategy,
    initial_capital=100000,
    commission=0.001,  # 0.1%
    slippage=0.0005    # 0.05%
)

results = backtester.run(prices, volumes)
backtester.print_summary(results)
```

### Exemplo Completo

Execute o exemplo com dados reais do mercado:

```bash
python example.py
```

## 📁 Estrutura do Projeto

```
.
├── factors.py          # Cálculo de fatores quantitativos
├── strategy.py         # Lógica da estratégia de trading
├── backtest.py         # Framework de backtesting
├── example.py          # Exemplo de uso com dados reais
└── requirements.txt    # Dependências do projeto
```

## 🧮 Fatores Implementados

### 1. Momentum (25%)
Retorno dos últimos 5 dias. Ações com momentum positivo tendem a continuar subindo no curto prazo.

```python
momentum = (preço_hoje / preço_5_dias_atrás) - 1
```

### 2. Mean Reversion (30%)
Z-score do preço em relação à média móvel de 20 dias. Identifica ações que se desviaram muito da média.

```python
z_score = (preço - MA_20) / std_20
signal = -z_score  # Invertido: compra quando abaixo da média
```

### 3. Volatilidade (20%)
Volatilidade realizada dos últimos 20 dias (anualizada). Preferimos ações com menor volatilidade para reduzir risco.

```python
volatility = std(retornos_20_dias) * sqrt(252)
```

### 4. Volume/Liquidez (15%)
Volume monetário médio dos últimos 20 dias. Garante que podemos entrar e sair das posições facilmente.

```python
dollar_volume = volume * preço
```

### 5. RSI - Relative Strength Index (10%)
Indicador de sobrecompra/sobrevenda de 14 períodos. Compra quando RSI < 30, vende quando RSI > 70.

```python
RSI = 100 - (100 / (1 + RS))
onde RS = média_ganhos / média_perdas
```

## ⚙️ Parâmetros Configuráveis

### ShortTermFactorStrategy

- `holding_period` (int): Número de dias para manter posições (padrão: 3)
- `top_n` (int): Número de ações a selecionar (padrão: 10)
- `factor_weights` (dict): Pesos de cada fator na composição do score

### Backtester

- `initial_capital` (float): Capital inicial (padrão: $100,000)
- `commission` (float): Taxa de corretagem por trade (padrão: 0.1%)
- `slippage` (float): Slippage estimado (padrão: 0.05%)

## 📈 Métricas de Performance

O backtester calcula automaticamente:

- **Total Return**: Retorno total do período
- **Sharpe Ratio**: Retorno ajustado ao risco (anualizado)
- **Maximum Drawdown**: Maior perda de pico a vale
- **Win Rate**: Porcentagem de dias com retorno positivo
- **Número de Trades**: Total de operações realizadas

## 💡 Exemplo de Output

```
==================================================
Short-Term Factor Strategy - Performance Summary
==================================================
Total Return:          25.40%
Sharpe Ratio:           1.85
Max Drawdown:          -8.30%
Win Rate:              58.20%
Total Days:             252
==================================================
```

## 🛠️ Customização

### Adicionar Novos Fatores

Para adicionar um novo fator, edite `factors.py`:

```python
class FactorCalculator:
    def calculate_new_factor(self, prices: pd.DataFrame) -> pd.DataFrame:
        # Sua lógica aqui
        return factor_scores
```

E atualize a estratégia em `strategy.py`:

```python
def calculate_all_factors(self, prices, volumes):
    factors = {
        # ... fatores existentes
        'new_factor': self.calculator.calculate_new_factor(prices)
    }
    return factors
```

### Ajustar Pesos dos Fatores

Experimente diferentes combinações de pesos:

```python
# Estratégia mais focada em momentum
factor_weights = {
    'momentum': 0.50,
    'mean_reversion': 0.20,
    'volatility': 0.15,
    'volume': 0.10,
    'rsi': 0.05
}

# Estratégia mais conservadora (mean reversion)
factor_weights = {
    'momentum': 0.15,
    'mean_reversion': 0.40,
    'volatility': 0.25,
    'volume': 0.15,
    'rsi': 0.05
}
```

## ⚠️ Avisos e Considerações

1. **Dados Históricos**: Certifique-se de ter dados de qualidade para backtest confiável
2. **Custos de Transação**: Ajuste comissão e slippage de acordo com sua corretora
3. **Overfitting**: Evite otimizar demais os parâmetros nos dados históricos
4. **Market Conditions**: Performance passada não garante resultados futuros
5. **Liquidez**: A estratégia funciona melhor com ações líquidas

## 📊 Próximos Passos

- [ ] Adicionar stop-loss e take-profit
- [ ] Implementar otimização de portfolio (Markowitz)
- [ ] Adicionar machine learning para pesos dinâmicos
- [ ] Implementar trading com margem
- [ ] Adicionar análise de setor/indústria
- [ ] Criar dashboard interativo

## 📝 Licença

Este projeto é fornecido "como está" para fins educacionais. Use por sua conta e risco.

## 🤝 Contribuições

Contribuições são bem-vindas! Sinta-se à vontade para abrir issues ou pull requests.

---

**Nota**: Esta estratégia foi desenvolvida para fins educacionais. Sempre faça sua própria pesquisa antes de investir dinheiro real.
