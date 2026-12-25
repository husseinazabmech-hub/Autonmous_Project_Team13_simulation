from setuptools import setup

package_name = 'ugv_dashboard'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
         ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='UGV Team',
    maintainer_email='user@example.com',
    description='UGV monitoring and manual control dashboard',
    license='MIT',
    entry_points={
        'console_scripts': [
            'dashboard = ugv_dashboard.dashboard:main',
            'task2_gui = ugv_dashboard.task2_gui:main',
            'ugv_gui = ugv_dashboard.task2_gui:main',
        ],
    },
)
