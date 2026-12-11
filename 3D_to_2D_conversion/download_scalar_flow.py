import subprocess

base_url = "https://dataserv.ub.tum.de/public.php/dav/files/m1521788"
scalar_flow_dataset_size = 100


  
for i in range(19, scalar_flow_dataset_size):
    # Basic download
    name = f"sim_{i:06}.tar"
    url = f"{base_url}/{name}"
    # Save to a specific path (-O) and resume interrupted downloads (-c)
    subprocess.run(["wget", "-c", url], check=True)
    # Extract into a specific target folder (-C)
    subprocess.run(["tar", "-xf", name, "-C", "../data"], check=True)
    #clean up
    subprocess.run(["rm", "-f", name], check=True)