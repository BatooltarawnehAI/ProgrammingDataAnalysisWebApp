from flask import Flask, render_template, request, redirect, url_for,session,send_file,flash,jsonify
import pandas as pd
import os
from werkzeug.utils import secure_filename
import plotly.express as px
import numpy as np
import nltk
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import country_converter as coco
import plotly.figure_factory as ff
import plotly.graph_objects as go
import seaborn as sns





app = Flask(__name__)
app.secret_key = 'supersecret'
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/login', methods=['POST'])
def login():
    return redirect(url_for('welcome'))

@app.route('/welcome', methods=['GET'])
def welcome():
    return render_template('welcome.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    file = request.files['file']
    if not file:
        return "No file uploaded", 400
    

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)
    
    session['uploaded_file'] = filename

    df = pd.read_csv(filepath)

    # numeric values
    numeric_df = df.select_dtypes(include='number')
    summary_df = numeric_df.describe().round(2)

    # check nu;lls
    nulls = df.isnull().sum()
    null_df = nulls[nulls > 0].to_frame(name='Missing Values')

    # o/p
    if null_df.empty:
        missing_message = " No missing values found."
        null_table = None
        null_headers = None
    else:
        missing_message = "Missing values found in the following columns:"
        null_table = null_df.reset_index().values.tolist()
        null_headers = ["Column", "Missing Values"]

    return render_template(
        'welcome.html',
        summary_table=summary_df.reset_index().values.tolist(),
        summary_headers=["Metric"] + list(summary_df.columns),
        null_table=null_table,
        null_headers=null_headers,
        missing_message=missing_message
    )


@app.route('/analysis', methods=['GET'])
def analysis():
    filename = session.get('uploaded_file')
    if not filename:
        return "No uploaded file found. Please upload a CSV from the Welcome page first.", 400

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    if not os.path.exists(filepath):
        return "Uploaded file not found on server.", 404

    df = pd.read_csv(filepath)

    duplicates = df[df.duplicated()]
    duplicate_count = len(duplicates)

    if duplicate_count == 0:
        message = "No duplicate rows found."
        table = None
        headers = None
    else:
        message = f"{duplicate_count} duplicate rows found."
        table = duplicates.reset_index(drop=True).values.tolist()
        headers = list(duplicates.columns)

    return render_template(
        'analysis.html',
        duplicate_message=message,
        duplicate_table=table,
        duplicate_headers=headers
    )

@app.route('/delete_duplicates', methods=['POST'])
def delete_duplicates():
    filename = session.get('uploaded_file')
    if not filename:
        flash("No uploaded file found.", "error")
        return redirect(url_for('analysis'))

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    if not os.path.exists(filepath):
        flash("Uploaded file not found on server.", "error")
        return redirect(url_for('analysis'))

    df = pd.read_csv(filepath)
    df_cleaned = df.drop_duplicates()

    cleaned_filename = f"cleaned_{filename}"
    cleaned_path = os.path.join(app.config['UPLOAD_FOLDER'], cleaned_filename)
    df_cleaned.to_csv(cleaned_path, index=False)

    # Flash message
    flash(" Duplicates removed successfully. Your cleaned file has been downloaded.", "success")

    return send_file(cleaned_path, as_attachment=True)

@app.route('/visualization')
def visualization():
    filename = session.get('uploaded_file')
    if not filename:
        return "No uploaded file found.", 400

    # Load the uploaded CSV file
    df = pd.read_csv(os.path.join(app.config['UPLOAD_FOLDER'], filename))

    # ----------------------------
    # 1. Experience Level Treemap
    # ----------------------------
    df['experience_level'] = df['experience_level'].replace({
        'EN': 'Entry-level',
        'MI': 'Mid-level',
        'SE': 'Senior-level',
        'EX': 'Executive-level'
    })

    ex_level = df['experience_level'].value_counts()

    fig = px.treemap(
        ex_level,
        path=[ex_level.index],
        values=ex_level.values,
        color=ex_level.index,
        color_discrete_sequence=px.colors.sequential.Blues,
        width=640,
        height=400,
        title='Experience Level'
    )

    percents = np.round((100 * ex_level.values / sum(ex_level.values)).tolist(), 2)
    fig.data[0].customdata = percents
    fig.data[0].texttemplate = '%{label}<br>%{value}<br>%{customdata}%'

    fig.update_layout(
        font=dict(size=18, family="Arial"),
        paper_bgcolor='white',
        plot_bgcolor='white'
    )

    plot_html = fig.to_html(full_html=False)

    # ----------------------------
    # 2. Job Titles Bar Chart
    # ----------------------------
    job_title_count = df['job_title'].nunique()

    top5_job_title = df['job_title'].value_counts().head(5)

    fig2 = px.bar(
        y=top5_job_title.values,
        x=top5_job_title.index,
        color=top5_job_title.index,
        color_discrete_sequence=px.colors.sequential.Blues,
        text=top5_job_title.values
    )

    fig2.update_layout(
        xaxis_title="Job Titles",
        yaxis_title="Count",
        font=dict(size=10, family="Arial"),
        template=None,
        plot_bgcolor='white',
        paper_bgcolor='white'
    )

    job_plot_html = fig2.to_html(full_html=False)

    # ----------------------------
    # 3. wordCloud
    # ----------------------------
    def Freq_df(cleanwordlist):
        freq_dist = nltk.FreqDist(cleanwordlist)
        df_freq = pd.DataFrame.from_dict(freq_dist, orient='index')
        df_freq.columns = ['Frequency']
        df_freq.index.name = 'Term'
        df_freq = df_freq.sort_values(by='Frequency', ascending=False).reset_index()
        return df_freq

    freq_df = Freq_df(df['job_title'].values.tolist())
    data = dict(zip(freq_df['Term'], freq_df['Frequency']))

    wordcloud = WordCloud(
        width=1000,
        height=400,
        background_color='white',
        colormap='Blues',
        max_words=50,
        max_font_size=100,
        random_state=88
    ).generate_from_frequencies(data)

    wordcloud_filename = "job_wordcloud.png"
    wordcloud_path = os.path.join('static/uploads', wordcloud_filename)
    plt.figure(figsize=(10, 4))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.tight_layout(pad=0)
    plt.savefig(wordcloud_path, format='png')
    plt.close()
    # ----------------------------
    # 4. Employment Type
    # ----------------------------
    df['employment_type'] = df['employment_type'].replace({
    'FT': 'Full-time',
    'PT': 'Part-time',
    'CT': 'Contract',
    'FL': 'Freelance'
    })

    type_grouped = df['employment_type'].value_counts()
    e_type = ['Full-time', 'Part-time', 'Contract', 'Freelance']
    fig3 = px.bar(
        x=e_type,
        y=type_grouped.values,
        color=e_type,
        text=type_grouped.values,
        color_discrete_sequence=px.colors.sequential.Blues
        )
    fig3.update_layout(
        xaxis_title="Employment Type",
        yaxis_title="Count",
        font=dict(size=17, family="Arial"),
        template=None,
        plot_bgcolor='white',
        paper_bgcolor='white'
        )
    fig3.update_traces(width=0.5)

    employment_plot_html = fig3.to_html(full_html=False)

    # ----------------------------
    # 5. Employee Residence
    # ----------------------------
    converted_country = coco.convert(names=df['employee_residence'], to="ISO3")
    df['employee_residence'] = converted_country
    residence = df['employee_residence'].value_counts()
    fig4 = px.choropleth(
        locations=residence.index,
        color=residence.values,
        color_continuous_scale=px.colors.sequential.Blues,
        title='Employee Location Distribution Map')
    fig4.update_layout(
        font=dict(size=12, family="Franklin Gothic"),
        paper_bgcolor='white',
        plot_bgcolor='white',
        template=None)
    
    residence_map_html = fig4.to_html(full_html=False)

    # Top 10 Employee Locations Horizontal Bar Chart
    df['employee_residence'] = coco.convert(names=df['employee_residence'], to='ISO3')
    residence = df['employee_residence'].value_counts()
    top10_employee_location = residence[:10]
    fig7 = px.bar(
        x=top10_employee_location.values,
        y=top10_employee_location.index,
        orientation='h',
        color=top10_employee_location.index,
        color_discrete_sequence=px.colors.sequential.Blues,
        text=top10_employee_location.values,
        title='Top 10 Employee Locations'
    )
    fig7.update_layout(
        xaxis_title="Number of Employees",
        yaxis_title="Country",
        font=dict(size=10, family="Franklin Gothic"),
        template=None,
        plot_bgcolor='white',
        paper_bgcolor='white'
    )
    top_locations_html = fig7.to_html(full_html=False)


    # ----------------------------
    # Company Size
    # ----------------------------
    grouped_size = df['company_size'].value_counts()
    fig9 = px.bar(
        y=grouped_size.values,
        x=grouped_size.index,
        color=grouped_size.index,
        color_discrete_sequence=px.colors.sequential.Blues,
        text=grouped_size.values,
        title='Distribution of Company Size'
    )
    fig9.update_traces(width=0.4)
    fig9.update_layout(
        xaxis_title="Company Size",
        yaxis_title="Count",
        font=dict(size=17, family="Franklin Gothic"),
        template=None,
        plot_bgcolor='white',
        paper_bgcolor='white'
    )
    company_size_plot_html = fig9.to_html(full_html=False)
   


    # ----------------------------
    # Work Year
    # ----------------------------
    wkyear = df['work_year'].value_counts()
    fig10 = px.pie(
        values=wkyear.values,
        names=wkyear.index,
        color_discrete_sequence=px.colors.sequential.Mint,
        )
    fig10.update_traces(
        textinfo='label+percent+value',
        textfont_size=12,
        marker=dict(line=dict(color='gray', width=2))
    )
    fig10.update_layout(
        font=dict(size=12, family="Franklin Gothic"),
        template=None,
        paper_bgcolor='white',
        legend=dict(orientation="h", y=-0.1)
    )
    work_year_plot_html = fig10.to_html(full_html=False)
    # ----------------------------
    # Salary in USD
    # ----------------------------
# Salary Box Plot

    fig_box = px.box(
        y=df['salary_in_usd'],
        title='BoxPlot',
        template=None,
        color_discrete_sequence=px.colors.sequential.Mint
    )
    fig_box.update_layout(
        font=dict(size=12, family="Franklin Gothic"),
        paper_bgcolor='white',
        plot_bgcolor='white'
    )
    salary_box_html = fig_box.to_html(full_html=False)

    hist_data = [df['salary_in_usd']]
    group_labels = ['salary_in_usd']
    fig_dist = ff.create_distplot(hist_data, group_labels, show_hist=False)
    fig_dist.update_layout(
        title='DistPlot',
        template=None,
        font=dict(size=12, family="Franklin Gothic"),
        paper_bgcolor='white',
        plot_bgcolor='white',
    )
    salary_dist_html = fig_dist.to_html(full_html=False)



    # ----------------------------
    # Remote Ratio
    # ----------------------------

    # Remote Ratio Horizontal Bar Chart
    remote_labels = ['Fully Remote', 'No Remote Work', 'Partially Remote']
    remote_counts = df['remote_ratio'].value_counts()
    remote_map = {
        100: 'Fully Remote',
        0: 'No Remote Work',
        50: 'Partially Remote'
    }
    df['remote_label'] = df['remote_ratio'].map(remote_map)
    fig_remote = px.bar(
        x=remote_counts.values,
        y=[remote_map.get(i) for i in remote_counts.index],
        orientation='h',
        color=[remote_map.get(i) for i in remote_counts.index],
        color_discrete_sequence=px.colors.sequential.Mint,
        text=remote_counts.values,
    )
    fig_remote.update_layout(
        xaxis_title="Number of Employees",
        font=dict(size=8, family="Franklin Gothic"),
        template=None,
        paper_bgcolor='white',
        plot_bgcolor='white'
    )
    remote_plot_html = fig_remote.to_html(full_html=False)

    # ----------------------------------------------
    # Relations between Remoto Ratio and Work Year
    # ----------------------------------------------

    # Remote Ratio by Work Year - Radar Plot
    remote_year = df.groupby(['work_year', 'remote_ratio']).size()
    ratio_2020 = np.round(remote_year[2020].values / remote_year[2020].values.sum(), 2)
    ratio_2021 = np.round(remote_year[2021].values / remote_year[2021].values.sum(), 2)
    ratio_2022 = np.round(remote_year[2022].values / remote_year[2022].values.sum(), 2)
    categories = ['No Remote Work', 'Partially Remote', 'Fully Remote']

    fig_radar = go.Figure()
    fig_radar.add_trace(go.Scatterpolar(r=ratio_2020, theta=categories, fill='toself', name='2020'))
    fig_radar.add_trace(go.Scatterpolar(r=ratio_2021, theta=categories, fill='toself', name='2021'))
    fig_radar.add_trace(go.Scatterpolar(r=ratio_2022, theta=categories, fill='toself', name='2022'))

    fig_radar.update_layout(
        polar=dict(radialaxis=dict(range=[0, 0.75])),
        font=dict(family="Franklin Gothic", size=12),
        showlegend=True,
        template=None,
        paper_bgcolor='white',
        plot_bgcolor='white'
    )
    remote_year_html = fig_radar.to_html(full_html=False)


    # ----------------------------------------------
    # Employment Type by Experience
    # ----------------------------------------------
    
    df['experience_level'] = df['experience_level'].replace({
        'EN': 'Entry-level',
        'MI': 'Mid-level',
        'SE': 'Senior-level',
        'EX': 'Executive-level'
    })

    exlevel_type = df.groupby(['experience_level', 'employment_type']).size().unstack().fillna(0)

    fig = go.Figure()
    for level in exlevel_type.index:
        fig.add_trace(go.Bar(
            name=level,
            x=exlevel_type.columns,
            y=exlevel_type.loc[level],
            text=exlevel_type.loc[level],
            marker=dict(line=dict(width=1))
        ))

    fig.update_layout(
        barmode='group',
        xaxis_title='Employment Type',
        yaxis_title='Count',
        template='plotly_white',
        font=dict(family="Franklin Gothic", size=10)
    )

    employment_experience_html = fig.to_html(full_html=False)


    # ----------------------------------------------
    # Top 3 Job Titles by Experience
    # ----------------------------------------------

    exlevel_job = df.groupby(['experience_level','job_title']).size()
    entry_top3 = exlevel_job['Entry-level'].sort_values(ascending=False)[:3]
    executive_top3 = exlevel_job['Executive-level'].sort_values(ascending=False)[:3]
    mid_top3 = exlevel_job['Mid-level'].sort_values(ascending=False)[:3]
    senior_top3 = exlevel_job['Senior-level'].sort_values(ascending=False)[:3]

    fig2 = go.Figure(data=[
        go.Bar(name='Entry-level', x=entry_top3.index, y=entry_top3.values,
               text=entry_top3.values, marker_color='mediumpurple'),
        go.Bar(name='Executive-level', x=executive_top3.index, y=executive_top3.values,
               text=executive_top3.values, marker_color='mediumvioletred'),
        go.Bar(name='Mid-level', x=mid_top3.index, y=mid_top3.values,
               text=mid_top3.values, marker_color='orchid'),
        go.Bar(name='Senior-level', x=senior_top3.index, y=senior_top3.values,
               text=senior_top3.values, marker_color='darkviolet'),
    ])
    fig2.update_layout(
        barmode='stack',
        xaxis_tickangle=-45,
        font=dict(family="Franklin Gothic", size=10),
        template='plotly_white'
    )
    top3_jobtitle_html = fig2.to_html(full_html=False)


    # ----------------------------------------------
    # Company Size by Experience
    # ----------------------------------------------

    
    exlevel_size = df.groupby(['experience_level','company_size']).size()
    fig3 = go.Figure(data=[
        go.Bar(name='Entry-level', x=exlevel_size['Entry-level'].index, y=exlevel_size['Entry-level'].values,
               text=exlevel_size['Entry-level'].values, marker_color='mediumpurple'),
        go.Bar(name='Executive-level', x=exlevel_size['Executive-level'].index, y=exlevel_size['Executive-level'].values,
               text=exlevel_size['Executive-level'].values, marker_color='mediumvioletred'),
        go.Bar(name='Mid-level', x=exlevel_size['Mid-level'].index, y=exlevel_size['Mid-level'].values,
               text=exlevel_size['Mid-level'].values, marker_color='orchid'),
        go.Bar(name='Senior-level', x=exlevel_size['Senior-level'].index, y=exlevel_size['Senior-level'].values,
               text=exlevel_size['Senior-level'].values, marker_color='darkviolet'),
    ])
    fig3.update_layout(
        barmode='group',
        xaxis_tickangle=-45,
        title='Company Size by Experience Level',
        font=dict(family="Franklin Gothic", size=10),
        template='plotly_white'
    )
    exlevel_size_html = fig3.to_html(full_html=False)

    # ----------------------------------------------
    # Pivot Table Heatmap
    # ----------------------------------------------

    pivot_table = df.pivot_table(index='experience_level', columns='employment_type', aggfunc='size', fill_value=0)

    plt.figure(figsize=(8, 6))
    heatmap = sns.heatmap(pivot_table, annot=True, fmt="d", cmap="RdPu", cbar=True, linewidths=0.5, linecolor='white')
    plt.xticks(rotation=0)
    plt.yticks(rotation=0)
    heatmap.figure.tight_layout()

    heatmap_path = os.path.join(app.config['UPLOAD_FOLDER'], 'heatmap.png')
    plt.savefig(heatmap_path)
    plt.close()


    # ----------------------------
    # Return rendered HTML page
    # ----------------------------
    return render_template(
        'visualization.html',
        plot_html=plot_html,
        job_plot_html=job_plot_html,
        job_title_count=job_title_count,
        wordcloud_image = f'uploads/{wordcloud_filename}',
        employment_plot_html=employment_plot_html,
        residence_map_html=residence_map_html,
        top_locations_html=top_locations_html,
        company_size_plot_html=company_size_plot_html,
        work_year_plot_html=work_year_plot_html,
        salary_box_html=salary_box_html,
        salary_dist_html=salary_dist_html,
        remote_plot_html=remote_plot_html,
        remote_year_html=remote_year_html,
        employment_experience_html=employment_experience_html,
        top3_jobtitle_html=top3_jobtitle_html,
        exlevel_size_html=exlevel_size_html,
        heatmap_image=heatmap_path


        

    )


@app.route('/filter', methods=['GET', 'POST'])
def filter_data():
    filename = session.get('uploaded_file')
    if not filename:
        return "No uploaded file found.", 400

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    df = pd.read_csv(filepath)
    print(df.columns.tolist())


    df.columns = df.columns.str.lower()  

    if request.method == 'POST':
        if 'min_salary' not in request.form or 'max_salary' not in request.form:
            return "Missing salary range values", 400

        try:
            min_salary = int(request.form['min_salary'])
            max_salary = int(request.form['max_salary'])
        except ValueError:
            return "Invalid salary input", 400

        filtered_df = df[(df['salary_in_usd'] >= min_salary) & (df['salary_in_usd'] <= max_salary)]
        table_data = filtered_df.head(100).values.tolist()
        headers = list(filtered_df.columns)
        return render_template('filter.html', table_data=table_data, headers=headers)

    return render_template('filter.html', table_data=None, headers=None)


if __name__ == '__main__':
    app.run(debug=True)
