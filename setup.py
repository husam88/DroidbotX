# DroidbotX: DroidBot (https://github.com/honeynet/droidbot) extended with a Gym environment and Q-learning exploration
from setuptools import setup, find_packages, findall
import os

setup(
    name='droidbotx',
    packages=find_packages(include=['droidbot', 'droidbot.adapter']),
    # this must be the same as the name above
    version='1.0.1',
    description='Q-learning based GUI test generation for Android apps, built on DroidBot.',
    author='Husam N. Yasin (DroidbotX); Yuanchun Li (original DroidBot)',
    license='MIT',
    url='https://github.com/husam88/DroidbotX',
    keywords=['testing', 'android', 'gui-testing', 'reinforcement-learning', 'q-learning'],  # arbitrary keywords
    classifiers=[
        # How mature is this project? Common values are
        #   3 - Alpha
        #   4 - Beta
        #   5 - Production/Stable
        'Development Status :: 4 - Beta',

        # Indicate who your project is intended for
        'Intended Audience :: Developers',
        'Topic :: Software Development :: Testing',

        # Pick your license as you wish (should match "license" above)
        'License :: OSI Approved :: MIT License',

        # Specify the Python versions you support here. In particular, ensure
        # that you indicate whether you support Python 2, Python 3 or both.
        'Programming Language :: Python :: 3.7',
    ],
    entry_points={
        'console_scripts': [
            'droidbot=start:main',
        ],
    },
    package_data={
        'droidbot': [os.path.relpath(x, 'droidbot') for x in findall('droidbot/resources/')]
    },
    # androidviewclient doesnot support pip install, thus you should install it with easy_install
    python_requires='>=3.6,<3.8',
    # exact pinned versions are in requirements.txt
    install_requires=['androguard>=3.4.0a1,<4', 'networkx', 'Pillow',
                      'gym<0.22', 'stable-baselines>=2.10,<3', 'tensorflow>=1.15,<2', 'numpy'],
)
