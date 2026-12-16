import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from local_functions.functions import get_data

st.set_page_config(page_title='Titanic: who survived?', page_icon='🚢', layout='wide')

URL = 'https://raw.githubusercontent.com/datasciencedojo/datasets/refs/heads/master/titanic.csv'

# Colours used in every chart: one for "died", one for "survived"
DIED = '#9aa5b1'
SURVIVED = '#2a6f97'


@st.cache_data
def load_data(url: str) -> pd.DataFrame:
    df = get_data(url)
    df['Outcome'] = df['Survived'].map({0: 'Died', 1: 'Survived'})
    df['Class'] = df['Pclass'].map({1: '1st', 2: '2nd', 3: '3rd'})
    df['Port'] = df['Embarked'].map({'C': 'Cherbourg', 'Q': 'Queenstown', 'S': 'Southampton'})
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 12, 18, 30, 50, 80],
                            labels=['Child (0-12)', 'Teen (13-18)', 'Young adult (19-30)',
                                    'Adult (31-50)', 'Senior (51+)'])
    return df


def survival_rate_bar(df: pd.DataFrame, column: str, title: str, order=None):
    '''Horizontal bar chart of the survival rate for each value of `column`.'''
    rates = df.groupby(column, observed=True)['Survived'].mean().mul(100)
    if order is not None:
        rates = rates.reindex(order)
    rates = rates.iloc[::-1]  # first category on top
    overall = df['Survived'].mean() * 100

    fig, ax = plt.subplots(figsize=(7, 0.6 * len(rates) + 1.2))
    bars = ax.barh(rates.index.astype(str), rates.values, color=SURVIVED, height=0.6)
    ax.axvline(overall, color='#444', linestyle='--', linewidth=1)
    ax.text(overall + 1, len(rates) - 0.4, f'overall {overall:.0f}%', fontsize=9, color='#444')
    ax.bar_label(bars, fmt='%.0f%%', padding=4, fontsize=10)
    ax.set_xlim(0, 105)
    ax.set_xlabel('Survival rate (%)')
    ax.set_title(title, loc='left', fontsize=12)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    return fig


def stacked_counts(df: pd.DataFrame, column: str, title: str, order=None):
    '''Stacked bar chart: how many passengers died / survived per value of `column`.'''
    counts = pd.crosstab(df[column], df['Outcome'])
    if order is not None:
        counts = counts.reindex(order)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(counts.index.astype(str), counts['Died'], color=DIED, label='Died')
    ax.bar(counts.index.astype(str), counts['Survived'], bottom=counts['Died'],
           color=SURVIVED, label='Survived')
    ax.set_ylabel('Passengers')
    ax.set_title(title, loc='left', fontsize=12)
    ax.legend(frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    return fig


df = load_data(URL)
n = len(df)
overall_rate = df['Survived'].mean()


# ---------------------------------------------------------------- slides

def slide_title():
    st.title('🚢 The Titanic: who survived?')
    st.subheader('An exploratory data analysis of the passengers of RMS Titanic')
    st.markdown(
        '''
        On **15 April 1912** the Titanic sank on her maiden voyage after hitting an iceberg.
        There were not enough lifeboats for everyone on board.

        In this presentation we use passenger data to answer one question:
        **did everyone have the same chance of surviving?**
        '''
    )
    c1, c2, c3 = st.columns(3)
    c1.metric('Passengers in the dataset', f'{n}')
    c2.metric('Survived', f'{df["Survived"].sum()}')
    c3.metric('Survival rate', f'{overall_rate:.0%}')
    st.caption(f'Data: {URL}')


def slide_data():
    st.header('The data')
    st.markdown(f'The dataset has **{n} rows** (one per passenger) and **{df.shape[1] - 5} original columns**.')
    original_cols = ['PassengerId', 'Survived', 'Pclass', 'Name', 'Sex', 'Age', 'SibSp',
                     'Parch', 'Ticket', 'Fare', 'Cabin', 'Embarked']
    st.dataframe(df[original_cols].head(10), hide_index=True)

    c1, c2 = st.columns([1, 1])
    with c1:
        st.subheader('Column meaning')
        st.markdown(
            '''
            | Column | Meaning |
            |---|---|
            | Survived | 0 = died, 1 = survived |
            | Pclass | Ticket class (1st, 2nd, 3rd) |
            | SibSp | Siblings / spouses on board |
            | Parch | Parents / children on board |
            | Fare | Ticket price (pounds) |
            | Embarked | Port: C = Cherbourg, Q = Queenstown, S = Southampton |
            '''
        )
    with c2:
        st.subheader('Missing values')
        missing = df[original_cols].isna().sum()
        missing = missing[missing > 0].sort_values(ascending=False)
        missing_df = pd.DataFrame({'Missing': missing, '% of rows': (missing / n * 100).round(1)})
        st.dataframe(missing_df)
        st.markdown(
            '**Cabin** is missing for most passengers, so we drop it. '
            '**Age** is missing for about 1 in 5: we ignore those rows only in age charts.'
        )


def slide_overall():
    st.header('Most passengers did not survive')
    c1, c2 = st.columns([2, 1])
    with c1:
        counts = df['Outcome'].value_counts().reindex(['Died', 'Survived'])
        fig, ax = plt.subplots(figsize=(7, 2.2))
        ax.barh(['Passengers'], counts['Died'], color=DIED, label='Died')
        ax.barh(['Passengers'], counts['Survived'], left=counts['Died'], color=SURVIVED, label='Survived')
        ax.text(counts['Died'] / 2, 0, f'Died\n{counts["Died"]}', ha='center', va='center', color='white', fontsize=12)
        ax.text(counts['Died'] + counts['Survived'] / 2, 0, f'Survived\n{counts["Survived"]}',
                ha='center', va='center', color='white', fontsize=12)
        ax.axis('off')
        fig.tight_layout()
        st.pyplot(fig)
    with c2:
        st.metric('Survival rate', f'{overall_rate:.0%}')
    st.markdown(
        f'Only **{overall_rate:.0%}** of the passengers in our data survived. '
        'This is our baseline: in the next slides we check which groups did better or worse than this.'
    )


def slide_sex():
    st.header('"Women and children first": sex')
    c1, c2 = st.columns(2)
    with c1:
        st.pyplot(stacked_counts(df, 'Sex', 'Passengers by sex'))
    with c2:
        st.pyplot(survival_rate_bar(df, 'Sex', 'Survival rate by sex'))
    rates = df.groupby('Sex')['Survived'].mean()
    st.success(
        f'Women survived at **{rates["female"]:.0%}**, men at only **{rates["male"]:.0%}**. '
        'Sex is the strongest single predictor of survival.'
    )


def slide_class():
    st.header('Money mattered: ticket class')
    order = ['1st', '2nd', '3rd']
    c1, c2 = st.columns(2)
    with c1:
        st.pyplot(stacked_counts(df, 'Class', 'Passengers by class', order))
    with c2:
        st.pyplot(survival_rate_bar(df, 'Class', 'Survival rate by class', order))

    st.subheader('Class and sex together')
    pivot = df.pivot_table(index='Class', columns='Sex', values='Survived', aggfunc='mean').mul(100).round(0)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    x = np.arange(len(pivot.index))
    w = 0.38
    b1 = ax.bar(x - w / 2, pivot['female'], w, color=SURVIVED, label='Female')
    b2 = ax.bar(x + w / 2, pivot['male'], w, color=DIED, label='Male')
    ax.bar_label(b1, fmt='%.0f%%', fontsize=9)
    ax.bar_label(b2, fmt='%.0f%%', fontsize=9)
    ax.set_xticks(x, pivot.index)
    ax.set_ylabel('Survival rate (%)')
    ax.set_ylim(0, 110)
    ax.legend(frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig, width='content')
    st.success(
        'Almost all 1st and 2nd class women survived; 3rd class women had about a coin flip. '
        'Men in 2nd and 3rd class had the lowest chance of all.'
    )


def slide_age():
    st.header('Age: children were favoured')
    with_age = df.dropna(subset=['Age'])
    c1, c2 = st.columns(2)
    with c1:
        bins = np.arange(0, 85, 5)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(with_age.loc[with_age['Survived'] == 0, 'Age'], bins=bins, color=DIED, label='Died')
        ax.hist(with_age.loc[with_age['Survived'] == 1, 'Age'], bins=bins, color=SURVIVED, alpha=0.85,
                label='Survived')
        ax.set_xlabel('Age (years)')
        ax.set_ylabel('Passengers')
        ax.set_title('Age distribution', loc='left', fontsize=12)
        ax.legend(frameon=False)
        ax.spines[['top', 'right']].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig)
    with c2:
        order = list(df['AgeGroup'].cat.categories)
        st.pyplot(survival_rate_bar(with_age, 'AgeGroup', 'Survival rate by age group', order))
    st.caption(f'{df["Age"].isna().sum()} passengers without a recorded age are excluded from this slide.')
    child_rate = with_age.loc[with_age['Age'] <= 12, 'Survived'].mean()
    st.success(f'Children aged 12 or under survived at **{child_rate:.0%}**, well above the {overall_rate:.0%} average.')


def slide_family_port():
    st.header('Family size and port of embarkation')
    c1, c2 = st.columns(2)
    with c1:
        fam = df.copy()
        fam['Family'] = pd.cut(fam['FamilySize'], bins=[0, 1, 4, 11],
                               labels=['Alone', 'Small (2-4)', 'Large (5+)'])
        st.pyplot(survival_rate_bar(fam, 'Family', 'Survival rate by family size',
                                    ['Alone', 'Small (2-4)', 'Large (5+)']))
        st.markdown('Passengers in **small families** did best; those travelling **alone** '
                    'or in **large families** did worse.')
    with c2:
        st.pyplot(survival_rate_bar(df.dropna(subset=['Port']), 'Port', 'Survival rate by port',
                                    ['Cherbourg', 'Queenstown', 'Southampton']))
        share_first = df.groupby('Port')['Pclass'].apply(lambda s: (s == 1).mean())
        st.markdown(
            f'Cherbourg passengers survived more often, but **{share_first["Cherbourg"]:.0%}** of them '
            f'were in 1st class (vs {share_first["Southampton"]:.0%} from Southampton): '
            'the port effect is mostly a class effect.'
        )


def slide_fare():
    st.header('Fare: paying more meant better odds')
    fig, ax = plt.subplots(figsize=(9, 3.5))
    data = [df.loc[df['Survived'] == 0, 'Fare'], df.loc[df['Survived'] == 1, 'Fare']]
    bp = ax.boxplot(data, vert=False, tick_labels=['Died', 'Survived'], patch_artist=True, showfliers=False,
                    widths=0.5)
    for patch, colour in zip(bp['boxes'], [DIED, SURVIVED]):
        patch.set_facecolor(colour)
    for median in bp['medians']:
        median.set_color('white')
    ax.set_xlabel('Fare (pounds, outliers hidden)')
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig)
    med = df.groupby('Outcome')['Fare'].median()
    st.success(f'The median fare of survivors was **£{med["Survived"]:.0f}**, '
               f'more than double that of those who died (**£{med["Died"]:.0f}**).')


def slide_explorer():
    st.header('Try it yourself')
    st.markdown('Pick a group of passengers and see how many survived.')
    c1, c2, c3 = st.columns(3)
    sexes = c1.multiselect('Sex', ['female', 'male'], default=['female', 'male'])
    classes = c2.multiselect('Class', ['1st', '2nd', '3rd'], default=['1st', '2nd', '3rd'])
    ages = c3.slider('Age', 0, 80, (0, 80))
    include_no_age = c3.checkbox('Include passengers with unknown age', value=True)

    age_ok = df['Age'].between(*ages)
    if include_no_age:
        age_ok = age_ok | df['Age'].isna()
    sel = df[df['Sex'].isin(sexes) & df['Class'].isin(classes) & age_ok]

    if sel.empty:
        st.warning('No passengers match these filters.')
        return
    m1, m2, m3 = st.columns(3)
    m1.metric('Passengers selected', len(sel))
    m2.metric('Survived', int(sel['Survived'].sum()))
    rate = sel['Survived'].mean()
    m3.metric('Survival rate', f'{rate:.0%}', delta=f'{(rate - overall_rate) * 100:+.0f} pts vs overall')
    st.dataframe(sel[['Name', 'Sex', 'Age', 'Class', 'Fare', 'Outcome']], hide_index=True, height=300)


def slide_conclusions():
    st.header('Conclusions')
    st.markdown(
        f'''
        Survival on the Titanic was **far from random**:

        1. **Sex** was decisive: women survived about 3.5 times more often than men.
        2. **Class** mattered: 1st class passengers survived much more often than 3rd class.
        3. **Children** had better odds than adults.
        4. **Fare** and **port** tell the same story as class: wealth bought a better chance.
        5. Travelling in a **small family** helped; being alone or in a large family did not.

        Overall, only **{overall_rate:.0%}** of passengers survived, but a 1st class woman
        had a very different night from a 3rd class man.

        **Next step:** use these features (Sex, Pclass, Age, Fare, FamilySize) to train a
        classifier that predicts survival.
        '''
    )


SLIDES = {
    'Title': slide_title,
    'The data': slide_data,
    'Overall survival': slide_overall,
    'Sex': slide_sex,
    'Class': slide_class,
    'Age': slide_age,
    'Family & port': slide_family_port,
    'Fare': slide_fare,
    'Explorer': slide_explorer,
    'Conclusions': slide_conclusions,
}
names = list(SLIDES)

# ---------------------------------------------------------------- navigation

if 'slide' not in st.session_state:
    st.session_state.slide = 0
    st.session_state.slide_picker = names[0]


def go(step: int):
    st.session_state.slide = int(np.clip(st.session_state.slide + step, 0, len(names) - 1))
    st.session_state.slide_picker = names[st.session_state.slide]  # keep sidebar in sync


def jump():
    st.session_state.slide = names.index(st.session_state.slide_picker)


st.sidebar.title('🚢 Titanic')
st.sidebar.radio('Slides', names, key='slide_picker', on_change=jump)
st.sidebar.progress((st.session_state.slide + 1) / len(names),
                    text=f'Slide {st.session_state.slide + 1} of {len(names)}')

SLIDES[names[st.session_state.slide]]()

st.divider()
left, mid, right = st.columns([1, 6, 1])
left.button('◀ Previous', on_click=go, args=(-1,), disabled=st.session_state.slide == 0,
            width='stretch')
right.button('Next ▶', on_click=go, args=(1,), disabled=st.session_state.slide == len(names) - 1,
             width='stretch')
