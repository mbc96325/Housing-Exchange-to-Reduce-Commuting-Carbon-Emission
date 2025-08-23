import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns



def plot_relocation_cost(save_fig = 0):

    # Set Nature-style font and palette
    font_size = 20
    plt.style.use('seaborn-white')
    sns.set_context("paper", font_scale=1.0)
    colors = sns.color_palette("colorblind")
    commute_color = '#B2505F'  # RGB(178, 80, 95)
    co2_color = '#4070AB'  # RGB(64, 112, 171)
    # Read your data
    data = pd.read_csv("../data/relocation_change.csv", sep=",")  # or sep="," if comma-separated

    # Rename column for clarity (optional)
    data["city"] = data["city"].replace("Singapore_ind", "Singapore")

    # Get list of cities
    cities = data["city"].unique()

    # Create figure


    for i, city in enumerate(cities):
        fig, axes = plt.subplots(1, 1, figsize=(5, 4))#), sharey=True
        ax = axes
        city_data = data[data["city"] == city]

        # Plot for each scenario
        for scenario, marker, linestyle in [
            ("near-optimal", 's', '-'),
            ("optimal", '^', ':')
        ]:
            subset = city_data[city_data["scenario"] == scenario]
            ax.plot(subset["relocation_cost"] * 100,
                    subset["commute_reduction"] * 100,
                    label=f"Commute Reduction",
                    color=commute_color,
                    linestyle=linestyle,
                    marker=marker,
                    linewidth=2.5,
                    markersize=7)

            # CO₂ reduction
            ax.plot(subset["relocation_cost"] * 100,
                    subset["co2_reduction"] * 100,
                    label=f"CO"+r'$_2$'+' Reduction',
                    color=co2_color,
                    linestyle=linestyle,
                    marker=marker,
                    linewidth=2.5,
                    markersize=7)
        # Aesthetics
        # ax.set_title(city, fontsize=14)
        # ax.set_xlabel("Relocation cost \n(% of new home price)", fontsize=font_size)
        # if i == 0:
        # ax.set_ylabel("Reduction (%)", fontsize=font_size)
        ax.tick_params(axis='both', labelsize=font_size)
        if city == 'Beijing':
            ax.set_xlim([0.9,3.2])
            x_tik = [round(1+0.7*(x),1) for x in range(4)]
            ax.set_xticks(x_tik,[f'{e}%' for e in x_tik])
            y_tik = [0, 10, 20, 30]
            ax.set_yticks(y_tik, [f'{e}%' for e in y_tik])
        elif city == 'Munich':
            ax.set_xlim([1.5,7.5])
            x_tik = [round(2+1.7*(x),1) for x in range(4)]
            ax.set_xticks(x_tik,[f'{e}%' for e in x_tik])
            y_tik = [0, 10, 20, 30]
            ax.set_yticks(y_tik, [f'{e}%' for e in y_tik])
        else:
            ax.set_xlim([0.9,3.2])
            x_tik = [round(1+0.7*(x),1) for x in range(4)]
            ax.set_xticks(x_tik,[f'{e}%' for e in x_tik])
            y_tik = [0, 10, 20, 30]
            ax.set_yticks(y_tik, [f'{e}%' for e in y_tik])
        ax.set_ylim(0, 35)
        # ax.spines['top'].set_visible(False)
        # ax.spines['right'].set_visible(False)



        # Adjust layout
        plt.subplots_adjust(wspace=0.25, right=0.85)
        plt.tight_layout()

        # Save or show
        if save_fig == 1:
            plt.savefig(f"img/relocation_cost_{city}.pdf", dpi=300)
        else:
            plt.show()

        #### plot label##########################
        fig, ax = plt.subplots(1, 1, figsize=(10, 4))  # ), sharey=True
        for scenario, marker, linestyle in [
            ("near-optimal", 's', '-'),
            ("optimal", '^', ':')
        ]:
            subset = city_data[city_data["scenario"] == scenario]
            ax.plot(subset["relocation_cost"] * 100,
                    subset["commute_reduction"] * 100,
                    label=f"Commute distance ({scenario})",
                    color=commute_color,
                    linestyle=linestyle,
                    marker=marker,
                    linewidth=2.5,
                    markersize=7)

            # CO₂ reduction
            ax.plot(subset["relocation_cost"] * 100,
                    subset["co2_reduction"] * 100,
                    label=f"CO"+r'$_2$'+f' emission ({scenario})',
                    color=co2_color,
                    linestyle=linestyle,
                    marker=marker,
                    linewidth=2.5,
                    markersize=7)
        # Aesthetics
        # ax.set_title(city, fontsize=14)
        ax.set_xlabel("Relocation cost (% of new home price)", fontsize=font_size)
        ax.set_ylabel("Reduction (%)", fontsize=font_size)
        ax.tick_params(axis='both', labelsize=font_size)
        ax.set_ylim(0, 1000)
        # Legend outside the plot
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(handles, labels, loc='center right', fontsize=font_size, frameon=False)

        # Adjust layout
        plt.subplots_adjust(wspace=0.25, right=0.85)
        plt.tight_layout()

        # Save or show
        if save_fig == 1:
            plt.savefig(f"img/relocation_cost_label.pdf", dpi=300)
        else:
            plt.show()



def plot_vot_gain(save_fig = 0):



    # Set Nature-style font and palette
    font_size = 20
    plt.style.use('seaborn-white')
    sns.set_context("paper", font_scale=1.0)
    colors = sns.color_palette("colorblind")
    commute_color = '#B2505F'  # RGB(178, 80, 95)
    co2_color = '#4070AB'  # RGB(64, 112, 171)
    # Read your data
    data = pd.read_csv("../data/vot_gain.csv", sep=",")  # or sep="," if comma-separated

    # Rename column for clarity (optional)
    data["city"] = data["city"].replace("Singapore_ind", "Singapore")

    # Get list of cities
    cities = data["city"].unique()
    data['gain'] = data['gain'] / data['sample_size'] * 10**6 / 10**3 # to k
    # Create figure
    a=1
    for i, city in enumerate(cities):
        fig, axes = plt.subplots(1, 1, figsize=(5, 4))#), sharey=True
        ax = axes
        city_data = data[data["city"] == city]

        # Plot for each scenario
        marker = 'o'
        linestyle = '-'

        subset = city_data.copy()
        ax.plot(subset["vot"] * 100,
                    subset["gain"],
                label=f"VOT Gain",
                color='gray',
                linestyle=linestyle,
                marker=marker,
                linewidth=3.5,
                markersize=10)

        # Aesthetics
        # ax.set_title(city, fontsize=14)
        # ax.set_xlabel("Relocation cost \n(% of new home price)", fontsize=font_size)
        # if i == 0:
        # ax.set_ylabel("Reduction (%)", fontsize=font_size)
        ax.tick_params(axis='both', labelsize=font_size)
        if city == 'Beijing':
            ax.set_xlim([28,68])
            x_tik = [round(30+12*(x),1) for x in range(4)]
            ax.set_xticks(x_tik,[f'{e}%' for e in x_tik])
            y_tik = [round(7+3.4*(x),2) for x in range(4)]
            ax.set_yticks(y_tik, [f'{e}' for e in y_tik])
            ax.set_ylim(6.5, 18)
        elif city == 'Munich':
            ax.set_xlim([28,68])
            x_tik = [round(30 + 12 * (x), 1) for x in range(4)]
            ax.set_xticks(x_tik, [f'{e}%' for e in x_tik])
            y_tik = [round(1 + 0.60 * (x), 2) for x in range(4)]
            ax.set_yticks(y_tik, [f'{str(round(e,2))+"0"}' for e in y_tik])
            ax.set_ylim(0.95, 3.0)
        else:
            ax.set_xlim([28,70])
            x_tik = [round(30+12*(x),1) for x in range(4)]
            ax.set_xticks(x_tik,[f'{e}%' for e in x_tik])
            y_tik = [round(3.1+1.20*(x),2) for x in range(4)]
            ax.set_yticks(y_tik, [f'{str(round(e,1))+"0"}' for e in y_tik])
            ax.set_ylim(3.0, 7)
        # ax.spines['top'].set_visible(False)
        # ax.spines['right'].set_visible(False)



        # Adjust layout
        plt.subplots_adjust(wspace=0.25, right=0.85)
        plt.tight_layout()

        # Save or show
        if save_fig == 1:
            plt.savefig(f"img/vot_gain_cost_{city}.pdf", dpi=300)
        else:
            plt.show()

    # Plot for each scenario

    fig, ax = plt.subplots(1, 1, figsize=(15, 4))  # ), sharey=True
    marker = 'o'
    linestyle = '-'

    subset = city_data.copy()
    ax.plot(subset["vot"] * 100,
            subset["gain"],
            label=f"VOT Gain",
            color='gray',
            linestyle=linestyle,
            marker=marker,
            linewidth=2.5,
            markersize=7)


    # Aesthetics
    # ax.set_title(city, fontsize=14)
    ax.set_xlabel("Value of Time (% Income)", fontsize=font_size)
    ax.set_ylabel("Utility Gain \n("+r'$\times10^3$'+" Local Currency)", fontsize=font_size)
    ax.tick_params(axis='both', labelsize=font_size)
    ax.set_ylim(0, 1000)
    # Legend outside the plot
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc='center right', fontsize=font_size, frameon=False)

    # Adjust layout
    plt.subplots_adjust(wspace=0.25, right=0.85)
    plt.tight_layout()

    # Save or show
    if save_fig == 1:
        plt.savefig(f"img/vot_gain_label.pdf", dpi=300)
    else:
        plt.show()


if __name__ == '__main__':
    plot_relocation_cost(save_fig = 1)
    plot_vot_gain(save_fig=1)