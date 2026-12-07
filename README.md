# Drive for Show, Putt for Dough?
Will Maheras

### Introduction

On the PGA Tour, making the cut is what separates players who get paid
from players who go home empty handed. After the first two rounds of a
tournament, roughly half the field is cut, and only the players who
survive play the weekend and earn money. For most players on tour,
consistently making cuts is what keeps them employed. This raises a
simple question: if a player wants to make more cuts, what part of his
game should he work on?

The phrase “drive for show, putt for dough”, has been a popular saying
in the golf world. The idea is that putting is actually what wins
players tournaments, but is that actually true? This project test
swhether that saying holds up in the data.

### Background

To compare different parts of the game, this project uses strokes
gained. Strokes gained measures how many strokes a player gains or loses
per round compared to the field. If Player A shot a 70 and the field, on
average, shot a 72, then Player A gained 2 strokes on the field. It is
split into four categories, off the tee, approach, around the green, and
putting. Since each is measured in strokes, they can be compared
directly.

### Data

The data covers PGA Tour tournaments from 2015-2022.

``` python
import pandas as pd
import numpy as np
import plotly.express as px
import statsmodels.api as sm
import plotly.io as pio
pio.renderers.default = 'png'

pga = pd.read_csv("ASA All PGA Raw Data - Tourn Level.csv")
pga.shape
```

    (36864, 37)

``` python
pga['date'] = pd.to_datetime(pga['date'])

pga = pga[['player', 'tournament id', 'date', 'season', 'no_cut', 'made_cut', 'Finish', 'sg_putt', 'sg_arg', 'sg_app', 'sg_ott']]

pga.head()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | player | tournament id | date | season | no_cut | made_cut | Finish | sg_putt | sg_arg | sg_app | sg_ott |
|----|----|----|----|----|----|----|----|----|----|----|----|
| 0 | Abraham Ancer | 401353224 | 2022-06-05 | 2022 | 0 | 1 | T32 | 0.20 | -0.13 | -0.08 | 0.86 |
| 1 | Adam Hadwin | 401353224 | 2022-06-05 | 2022 | 0 | 1 | T18 | 0.36 | 0.75 | 0.31 | 0.18 |
| 2 | Anirban Lahiri | 401353224 | 2022-06-05 | 2022 | 0 | 0 | CUT | -0.56 | 0.74 | -1.09 | 0.37 |
| 3 | Adam Long | 401353224 | 2022-06-05 | 2022 | 0 | 0 | CUT | -1.46 | -1.86 | -0.02 | 0.80 |
| 4 | Alexander Noren | 401353224 | 2022-06-05 | 2022 | 0 | 0 | CUT | 0.53 | -0.36 | -1.39 | 0.19 |

</div>

Only the columns needed for this question are kept, and the date column
is converted from text to an actual date.

### Cleaning Data

Duplicates and tournaments without a cut are removed, since everyone
“makes” the cut in those events. Withdrawals and disqualifications are
also removed because those players did not actually miss the cut.
Lastly, rows missing strokes gained are dropped.

``` python
pga = pga.drop_duplicates(subset=['player', 'tournament id'])
pga = pga[pga['no_cut'] == 0]
pga = pga.query("Finish not in ['WD', 'W/D', 'DQ']")
pga = pga.dropna()
pga.shape
```

    (27176, 11)

### Does putting win tournaments?

``` python
pga['made_cut'].mean() # Share of players who made the cut
```

    np.float64(0.5661981159846924)

Players make the cut about 57% of the time, which is close to a coin
flip each week.

``` python
stats = ['sg_ott', 'sg_app', 'sg_arg', 'sg_putt']
cut_means = pga.groupby('made_cut')[stats].mean().reset_index()

cut_means
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | made_cut | sg_ott    | sg_app    | sg_arg    | sg_putt   |
|-----|----------|-----------|-----------|-----------|-----------|
| 0   | 0        | -0.273557 | -0.574769 | -0.237771 | -0.592636 |
| 1   | 1        | 0.138080  | 0.269000  | 0.114768  | 0.242668  |

</div>

``` python
cut_long = cut_means.melt(id_vars='made_cut', var_name='stat', value_name='strokes_gained')

cut_long['made_cut'] = cut_long['made_cut'].replace({0: 'Missed cut', 1: 'Made cut'})

px.bar(cut_long, x='stat', y='strokes_gained', color='made_cut', barmode='group',
     title='Cut makers vs. cut missers')
```

![](pga_project_files/figure-commonmark/cell-7-output-1.png)

Cut makers are better in every category, with the largest gaps in
approach and putting. This seems to support “putt for dough.” However, a
good putting week could just be luck, so the next step looks at which
skills carry over from season to season.

### Luck or skill?

Each player’s results are summarized by season. Only seasons with at
least 10 events are kept, since a few tournaments is not enough to judge
a player.

``` python
seasons = pga.groupby(['player', 'season']).agg({
    'made_cut': ['count', 'mean'],
    'sg_ott': 'mean',
    'sg_app': 'mean',
    'sg_arg': 'mean',
    'sg_putt': 'mean'
}).reset_index()

seasons.columns = ['player', 'season', 'events', 'cut_rate'] + stats
seasons = seasons[seasons['events'] >= 10]

seasons.head()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | player         | season | events | cut_rate | sg_ott    | sg_app    | sg_arg   | sg_putt   |
|-----|----------------|--------|--------|----------|-----------|-----------|----------|-----------|
| 0   | Aaron Baddeley | 2015   | 15     | 0.533333 | -0.550667 | -0.945333 | 0.314000 | 0.346000  |
| 1   | Aaron Baddeley | 2016   | 16     | 0.562500 | -0.556875 | -0.415000 | 0.437500 | 0.446250  |
| 2   | Aaron Baddeley | 2017   | 14     | 0.357143 | -0.849286 | 0.319286  | 0.270000 | 0.156429  |
| 3   | Aaron Baddeley | 2018   | 22     | 0.545455 | -0.472273 | -0.001364 | 0.601364 | -0.138182 |
| 4   | Aaron Baddeley | 2019   | 15     | 0.600000 | -0.454000 | -0.408667 | 0.347333 | 0.546000  |

</div>

``` python
# Line up each season with the same player's next season
next_season = seasons.rename(columns={'cut_rate': 'next_cut_rate',
         'sg_ott': 'next_sg_ott',
         'sg_app': 'next_sg_app',
         'sg_arg': 'next_sg_arg',
         'sg_putt': 'next_sg_putt'})

next_season['season'] = next_season['season'] - 1
next_season = next_season.drop(columns='events')
both = pd.merge(seasons, next_season, on=['player', 'season'], how='inner')

both.head()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | player | season | events | cut_rate | sg_ott | sg_app | sg_arg | sg_putt | next_cut_rate | next_sg_ott | next_sg_app | next_sg_arg | next_sg_putt |
|----|----|----|----|----|----|----|----|----|----|----|----|----|----|
| 0 | Aaron Baddeley | 2015 | 15 | 0.533333 | -0.550667 | -0.945333 | 0.314000 | 0.346000 | 0.562500 | -0.556875 | -0.415000 | 0.437500 | 0.446250 |
| 1 | Aaron Baddeley | 2016 | 16 | 0.562500 | -0.556875 | -0.415000 | 0.437500 | 0.446250 | 0.357143 | -0.849286 | 0.319286 | 0.270000 | 0.156429 |
| 2 | Aaron Baddeley | 2017 | 14 | 0.357143 | -0.849286 | 0.319286 | 0.270000 | 0.156429 | 0.545455 | -0.472273 | -0.001364 | 0.601364 | -0.138182 |
| 3 | Aaron Baddeley | 2018 | 22 | 0.545455 | -0.472273 | -0.001364 | 0.601364 | -0.138182 | 0.600000 | -0.454000 | -0.408667 | 0.347333 | 0.546000 |
| 4 | Aaron Baddeley | 2019 | 15 | 0.600000 | -0.454000 | -0.408667 | 0.347333 | 0.546000 | 0.466667 | -0.882000 | -0.224667 | 0.403333 | 0.213333 |

</div>

Each season is merged with the same player’s next season. A player’s
2017 stats line up with his 2018 results. An inner join keeps only
players who have back to back seasons.

### Which skills carry over each season?

If a skill is real, a player who is good at it one year should still be
good at it the next. A regression for each stat uses this season to
predict next season, and a higher R-squared means the skill carries over
more.

``` python
carry_over = pd.DataFrame({
    'stat': stats,
    'r_squared': [sm.OLS(both['next_' + s],
sm.add_constant(both[s])).fit().rsquared for s in stats]
})

carry_over
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | stat    | r_squared |
|-----|---------|-----------|
| 0   | sg_ott  | 0.489099  |
| 1   | sg_app  | 0.253600  |
| 2   | sg_arg  | 0.238879  |
| 3   | sg_putt | 0.154911  |

</div>

``` python
px.scatter(both, x='sg_ott', y='next_sg_ott', opacity=0.4,
     title='Off the tee: this season vs. next season')
```

![](pga_project_files/figure-commonmark/cell-11-output-1.png)

``` python
px.scatter(both, x='sg_putt', y='next_sg_putt', opacity=0.4,
     title='Putting: this season vs. next season')
```

![](pga_project_files/figure-commonmark/cell-12-output-1.png)

Last season’s driving explains about 49% of next season’s driving,
compared to only about 15% for putting. Therefore, a good driver tends
to stay a good driver, while a great putting year says little about the
next one.

``` python
px.bar(carry_over, x='stat', y='r_squared',
    title='Which skills carry over to next season?')
```

![](pga_project_files/figure-commonmark/cell-13-output-1.png)

Driving carries over the most and putting carries over the least, with
approach and around the green in the middle.

## Model: Predicting next season’s cut rate

This linear regression predicts next season’s cut rate using this
season’s strokes gained.

``` python
X = both[stats]
X = sm.add_constant(X)
y = both['next_cut_rate']
cut_model = sm.OLS(y, X).fit()
cut_model.summary()
```

|                   |                  |                     |          |
|-------------------|------------------|---------------------|----------|
| Dep. Variable:    | next_cut_rate    | R-squared:          | 0.258    |
| Model:            | OLS              | Adj. R-squared:     | 0.255    |
| Method:           | Least Squares    | F-statistic:        | 86.15    |
| Date:             | Sun, 06 Dec 2026 | Prob (F-statistic): | 7.92e-63 |
| Time:             | 23:00:12         | Log-Likelihood:     | 491.50   |
| No. Observations: | 995              | AIC:                | -973.0   |
| Df Residuals:     | 990              | BIC:                | -948.5   |
| Df Model:         | 4                |                     |          |
| Covariance Type:  | nonrobust        |                     |          |

OLS Regression Results {.simpletable quarto-postprocess="true"}

|         |        |         |         |          |         |         |
|---------|--------|---------|---------|----------|---------|---------|
|         | coef   | std err | t       | P\>\|t\| | \[0.025 | 0.975\] |
| const   | 0.5957 | 0.005   | 124.590 | 0.000    | 0.586   | 0.605   |
| sg_ott  | 0.1665 | 0.014   | 12.312  | 0.000    | 0.140   | 0.193   |
| sg_app  | 0.0973 | 0.012   | 7.891   | 0.000    | 0.073   | 0.121   |
| sg_arg  | 0.1161 | 0.020   | 5.740   | 0.000    | 0.076   | 0.156   |
| sg_putt | 0.0769 | 0.013   | 5.971   | 0.000    | 0.052   | 0.102   |

|                |        |                   |          |
|----------------|--------|-------------------|----------|
| Omnibus:       | 14.088 | Durbin-Watson:    | 1.997    |
| Prob(Omnibus): | 0.001  | Jarque-Bera (JB): | 14.283   |
| Skew:          | -0.281 | Prob(JB):         | 0.000792 |
| Kurtosis:      | 3.169  | Cond. No.         | 4.42     |

<br/><br/>Notes:<br/>[1] Standard Errors assume that the covariance matrix of the errors is correctly specified.

All four stats are significant, but one stroke gained off the tee is
worth about 17 percentage points in next season’s cut rate compared to
about 8 for putting, even though the R-squared of 0.26 shows a lot of a
season still comes down to luck.

## Simulation: what should a player work on?

Simulating a pga season 10,000 times to see what the model means in
actual cuts. The 0.5 value signifies a half stroke improvement in one
category which then tests its significance.

``` python
sims = pd.DataFrame()
for stat in ['none'] + stats:# start from a typical player each time
    player = both[stats].mean()
    if stat != 'none':
       player[stat] = player[stat] + 0.5
    prob = cut_model.params['const'] + (cut_model.params[stats] * player).sum()
    sims[stat] = np.random.binomial(25, prob, 10000)

sims.head()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | none | sg_ott | sg_app | sg_arg | sg_putt |
|-----|------|--------|--------|--------|---------|
| 0   | 14   | 18     | 14     | 18     | 14      |
| 1   | 17   | 14     | 15     | 17     | 17      |
| 2   | 15   | 14     | 15     | 13     | 18      |
| 3   | 13   | 16     | 13     | 17     | 16      |
| 4   | 14   | 20     | 17     | 14     | 14      |

</div>

``` python
sims_long = sims.melt(var_name='improvement', value_name='cuts_made')

px.box(sims_long, x='improvement', y='cuts_made',
       title='Simulated seasons for a typical player (25 events)')
```

![](pga_project_files/figure-commonmark/cell-16-output-1.png)

## Results

``` python
results = sims_long.groupby('improvement')['cuts_made'].mean().reset_index()

results['extra_cuts'] = results['cuts_made'] - sims['none'].mean()

results
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | improvement | cuts_made | extra_cuts |
|-----|-------------|-----------|------------|
| 0   | none        | 14.8076   | 0.0000     |
| 1   | sg_app      | 16.0630   | 1.2554     |
| 2   | sg_arg      | 16.2492   | 1.4416     |
| 3   | sg_ott      | 16.8660   | 2.0584     |
| 4   | sg_putt     | 15.7638   | 0.9562     |

</div>

``` python
px.bar(results[results['improvement'] != 'none'], x='improvement', y='extra_cuts',
       title='Extra cuts per season from a half stroke improvement')
```

![](pga_project_files/figure-commonmark/cell-18-output-1.png)

A typical player makes about 15 of 25 cuts, and a half stroke
improvement off the tee adds about 2 more per season, while the same
improvement in putting adds only about 1.

Since half a stroke is harder to gain in some categories than others,
the comparison is repeated using a one standard deviation improvement
for each skill.

``` python
# same idea, but a one standard deviation improvement for each skill
fair = pd.DataFrame({
    'std': both[stats].std(),
    'coef': cut_model.params[stats]
})
fair['extra_cuts'] = fair['coef'] * fair['std'] * 25
fair
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|         | std      | coef     | extra_cuts |
|---------|----------|----------|------------|
| sg_ott  | 0.368354 | 0.166540 | 1.533642   |
| sg_app  | 0.402428 | 0.097291 | 0.978812   |
| sg_arg  | 0.238771 | 0.116092 | 0.692988   |
| sg_putt | 0.372184 | 0.076887 | 0.715403   |

</div>

Driving still comes out on top with about 1.5 extra cuts compared to 0.7
for putting, so the result holds up.

### Conclusion and Limitations

In a single week, cut makers putt better than cut missers which makes
the phrase seem true. However, much of that difference is from hot and
cold weeks. Driving is the most consistent skill and the best predictor
of future cuts, while putting is the least consistent. Therefore, a
player trying to make more cuts over a full season should focus on his
driving.

The data has several limitations. The data itself was good but not
perfect, several tournaments did not track certain strokes gained
metrics. Additionally the data does not account for weather which
greatly affects how players perform. Lastly, the model only explains
about a quarter of next season’s cut rate which shows how much luck
still plays a role in golf.
